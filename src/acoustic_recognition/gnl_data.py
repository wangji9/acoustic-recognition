"""Frozen signal tokens and disjoint data partitions for normality transfer."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
import soundfile as sf

from .benchmark_data import filename_label, labels_from_names, sections


@dataclass
class Cohort:
    dataset: str
    name: str
    train: np.ndarray
    calibration: np.ndarray
    test: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    train_ids: np.ndarray
    calibration_ids: np.ndarray
    test_domains: np.ndarray | None = None


def signal_tokens(signal):
    """Use identical relative-time features for a microphone, accelerometer or telemetry channel."""
    signal=np.asarray(signal,dtype=np.float32)
    n=signal.shape[-1]//8
    chunks=signal[...,:8*n].reshape(*signal.shape[:-1],8,n)
    mean=chunks.mean(-1)
    amplitude=np.square(chunks).mean(-1)**.5
    scale=np.sqrt(np.square(signal).mean(-1,keepdims=True)).clip(1e-8)
    local=(chunks-mean[...,None])/scale[...,None]
    width=min(n,512)
    offsets=np.linspace(0,n-width,4,dtype=int)
    frames=local[...,offsets[:,None]+np.arange(width)]
    spec=np.square(np.abs(np.fft.rfft(frames*np.hanning(width),axis=-1))).mean(-2)[...,1:]
    spec=spec/spec.sum(-1,keepdims=True).clip(1e-9)
    coordinates=np.linspace(0,spec.shape[-1]-1,24)
    low=coordinates.astype(int)
    high=np.minimum(low+1,spec.shape[-1]-1)
    power=spec[...,low]*(1-coordinates%1)+spec[...,high]*(coordinates%1)
    autocorrelation=[]
    for lag in (1,2,4,8):
        autocorrelation.append((local[...,lag:]*local[...,:-lag]).mean(-1)/np.square(local).mean(-1).clip(1e-8))
    quantiles=np.quantile(local,(.05,.25,.5,.75,.95),axis=-1)
    variation=np.sqrt(np.square(np.diff(chunks,axis=-1)).mean(-1))/scale
    crossings=(np.signbit(local[...,1:])!=np.signbit(local[...,:-1])).mean(-1)
    stats=[np.sign(mean)*np.log1p(np.abs(mean)/scale),np.log((amplitude/scale).clip(1e-6)),
           np.log1p(np.abs(local).max(-1)),np.log1p(variation),crossings,
           *autocorrelation,*[np.arcsinh(q) for q in quantiles]]
    return np.concatenate((np.log1p(24*power),np.stack(stats,axis=-1)),axis=-1).astype(np.float32)


def audio_token(path):
    x,_=sf.read(path,dtype="float32",always_2d=True)
    x=x.T[:2]
    if len(x)==1:
        x=np.repeat(x,2,axis=0)
    return signal_tokens(x)


def save_cache(path,**values):
    path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(".pending")
    with pending.open("wb") as f:
        np.savez(f,**values)
    pending.replace(path)


def prepare_audio(data_root,cache,project,dataset,split,workers,cap=480,frozen=None):
    official=labels_from_names(dataset,split,project)
    with ThreadPoolExecutor(workers) as pool:
        for section in sections(data_root,dataset,split):
            path=cache/dataset/split/(section.key+".npz")
            if path.is_file():
                continue
            # Limit the archived normal bank per section before feature extraction,
            # preserving all scarce target-domain observations.
            rng=np.random.default_rng(2026)
            training=[]
            for domain in ("source","target"):
                items=[p for p in section.train if p.name.split("_")[2]==domain]
                training.extend(items if cap is None else sorted(rng.choice(items,min(len(items),cap),replace=False).tolist()))
            if not training or not section.test:
                raise FileNotFoundError(f"{dataset}/{split}/{section.key} lacks released recordings")
            if frozen is not None:
                location=frozen/dataset/split/"beats_segments"
                offsets={p:i for i,p in enumerate(section.train)}
                train=np.load(location/(section.key+"-train.npy"),mmap_mode="r")[[offsets[p] for p in training]]
                test=np.load(location/(section.key+"-test.npy"),mmap_mode="r")
            else:
                train=np.stack(list(pool.map(audio_token,training)))
                test=np.stack(list(pool.map(audio_token,section.test)))
            annotations=[official[section.machine,p.name] if split=="eval" else filename_label(p.name)
                         for p in section.test]
            save_cache(path,train=train,test=test,y=[y for _,y in annotations],domain=[g for g,_ in annotations],
                       train_domain=[p.name.split("_")[2] for p in training],
                       train_ids=[p.name for p in training],ids=[p.name for p in section.test])
            print(f"Prepared {dataset}/{split}/{section.key} {len(train)} normal + {len(test)} test",flush=True)


def audio_cohorts(cache,dataset,split,seed,sensor=None):
    for path in sorted((cache/dataset/split).glob("*.npz")):
        with np.load(path) as z:
            train,test=z["train"],z["test"]
            if sensor is not None:
                train,test=train[:,sensor:sensor+1],test[:,sensor:sensor+1]
            for domain in ("source","target"):
                rng=np.random.default_rng(seed)
                idx=rng.permutation(np.flatnonzero(z["train_domain"]==domain))
                keep=z["domain"]==domain
                n=max(1,len(idx)//4)
                a,b=idx[n:],idx[:n]
                yield Cohort(f"{dataset}-{split}",path.stem+"/"+domain,train[a],train[b],test[keep],z["y"][keep],
                             z["ids"][keep],z["train_ids"][a],z["train_ids"][b])


def pooled_eval_cohorts(cache,seed):
    """Use one shared normal bank and scoring rule per unseen machine."""
    for path in sorted((cache/"dcase2026/eval").glob("*.npz")):
        with np.load(path) as z:
            rng=np.random.default_rng(seed)
            training,calibration=[],[]
            for domain in ("source","target"):
                ids=rng.permutation(np.flatnonzero(z["train_domain"]==domain))
                count=max(1,len(ids)//10)
                training.extend(ids[count:])
                calibration.extend(ids[:count])
            a,b=np.asarray(training),np.asarray(calibration)
            yield Cohort("dcase2026-official-eval",path.stem,z["train"][a],z["train"][b],z["test"],
                         z["y"],z["ids"],z["train_ids"][a],z["train_ids"][b],z["domain"])


def vibration_cohorts(root):
    directory=root/"CWRU/12k-drive-end"
    normal=(97,98,99,100)
    faults=(105,118,130,169,185,197,209,222,234)
    for load,number in enumerate(normal):
        ids_to_read=(number,*(i+load for i in faults))
        if not all((directory/f"{record}.mat").exists() for record in ids_to_read):
            continue
        records=[]
        for record in ids_to_read:
            values=loadmat(directory/f"{record}.mat")
            sensors=[]
            for kind in ("DE","FE"):
                suffix=f"_{kind}_time"
                key=f"X{record:03}{suffix}"
                vector=values.get(key)
                if vector is None:
                    vector=next(v for k,v in values.items() if k.endswith(suffix))
                signal=vector.reshape(-1)
                if record==number:
                    # The normal baseline releases use 48 kHz. The selected fault files use 12 kHz.
                    signal=resample_poly(signal,1,4)
                sensors.append(signal)
            data=np.stack([x[:min(map(len,sensors))] for x in sensors])
            width=2048
            frames=data[:,:data.shape[-1]//width*width].reshape(2,-1,width).transpose(1,0,2)
            tokens=signal_tokens(frames.reshape(-1,width)).reshape(len(frames),2,8,-1)
            records.append((tokens,np.array([f"{record}.mat:{i*width}" for i in range(len(tokens))])))
        x,ids=records[0]
        limit=len(x)//3
        # Contiguous nonoverlapping windows separated by gaps between normal partitions.
        test=np.concatenate([x[2*limit+1:],*[v for v,_ in records[1:]]])
        files=np.concatenate([ids[2*limit+1:],*[v for _,v in records[1:]]])
        y=np.r_[np.zeros(len(x[2*limit+1:]),dtype=int),np.ones(len(test)-len(x[2*limit+1:]),dtype=int)]
        for sensor,name in enumerate(("drive-end","fan-end")):
            view=slice(sensor,sensor+1)
            yield Cohort("CWRU",f"load{load}/{name}",x[:limit,view],x[limit+1:2*limit,view],test[:,view],
                         y,files,ids[:limit],ids[limit+1:2*limit])


def telemetry_cohorts(root):
    directory=root/"SMD"
    for path in sorted((directory/"train").glob("machine-*.txt")):
        if not (directory/"test"/path.name).is_file() or not (directory/"test_label"/path.name).is_file():
            continue
        width=128
        def prepare(values):
            count=len(values)//width
            windows=values[:count*width].reshape(count,width,-1).transpose(0,2,1)
            v=signal_tokens(windows.reshape(-1,width)).reshape(count,windows.shape[1],8,-1)
            return np.stack([g.mean(1) for g in np.array_split(v,2,axis=1)],axis=1)
        normal=prepare(np.loadtxt(path,delimiter=",",dtype=np.float32))
        test=prepare(np.loadtxt(directory/"test"/path.name,delimiter=",",dtype=np.float32))
        labels=np.loadtxt(directory/"test_label"/path.name,dtype=int)
        y=labels[:len(test)*width].reshape(-1,width).max(1)
        n=len(normal)*3//4
        fields=lambda part,count:np.array([f"{part}/{path.stem}:{i*width}" for i in range(count)])
        ids=fields("train",len(normal))
        if np.unique(y).size==2:
            yield Cohort("SMD",path.stem,normal[:n],normal[n:],test,y,fields("test",len(test)),ids[:n],ids[n:])
