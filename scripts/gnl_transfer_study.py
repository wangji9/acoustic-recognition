"""Train a shared DCASE source adapter and test transfer with fixed normal-support budgets."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch

from acoustic_recognition.gnl_data import audio_cohorts, pooled_eval_cohorts, telemetry_cohorts, vibration_cohorts
from acoustic_recognition.models import gnl
from acoustic_recognition.evaluation import metrics_for_section as dcase_metrics, summarize as dcase_summary
from report_six_directions import save


SEEDS=(42,13711,2026)
SHOTS=(0,5,20,-1)
LEVELS=np.asarray([.01,.05,.10])


def split_conformal(probe,normal):
    ordered=np.sort(normal)
    return (1+len(ordered)-np.searchsorted(ordered,probe,side="left"))/(1+len(ordered))


def weighted_conformal(query,cal,q_weights,c_weights):
    order=np.argsort(cal)
    running=np.r_[0,np.cumsum(c_weights[order])]
    index=np.searchsorted(cal[order],query,side="left")
    return (q_weights+running[-1]-running[index])/(q_weights+running[-1])


def weights(z,center,spread,target):
    # Plug-in covariate shift model, with bounded log weights for small supports.
    diff=((target-center)/spread).clamp(-1.25,1.25)
    distance=((z-center)/spread*diff).mean(-1)
    return distance.clamp(-2,2).exp().cpu().numpy()


def metrics(labels,score,conformal):
    x,y,_=roc_curve(labels,score)
    at95=float(x[np.flatnonzero(y>=.95)[0]])
    fprs=[(conformal[labels==0]<=level).mean() for level in LEVELS]
    return dict(auroc=roc_auc_score(labels,score),pauc=roc_auc_score(labels,score,max_fpr=.10),
                auprc=average_precision_score(labels,score),fpr_at_tpr95=at95,fpr05=fprs[1],
                calibration_error=float(np.abs(np.asarray(fprs)-LEVELS).mean()))


def take_support(cohort,shots,seed):
    rng=np.random.default_rng(seed)
    if shots<0:
        return np.arange(len(cohort.train)),np.arange(len(cohort.calibration))
    ncal=min(len(cohort.calibration),shots//3)
    nfit=min(len(cohort.train),shots-ncal)
    ncal=min(len(cohort.calibration),shots-nfit)
    nfit=min(len(cohort.train),shots-ncal)
    return rng.permutation(len(cohort.train))[:nfit],rng.permutation(len(cohort.calibration))[:ncal]


def dataset_map(cache,root,datasets,seed):
    for name in datasets:
        if name=="cwru":
            yield from vibration_cohorts(root)
        elif name=="smd":
            yield from telemetry_cohorts(root)
        elif name=="dcase2026-far":
            for c in audio_cohorts(cache,"dcase2026","dev",seed,sensor=1):
                if c.name.endswith("/target"):
                    c.dataset+="-far"
                    yield c
        else:
            dataset,split=name.split(":")
            if name=="dcase2026:eval":
                path=cache if cache.name=="gnl-beats" else cache.parent/"gnl-official"
                yield from pooled_eval_cohorts(path,seed)
                continue
            for c in audio_cohorts(cache,dataset,split,seed):
                if name!="dcase2026:dev" or c.name.endswith("/target"):
                    if np.unique(c.labels).size==2 and len(c.train) and len(c.calibration):
                        yield c


def training_domains(cache,seed):
    return [c for c in audio_cohorts(cache,"dcase2026","dev",seed,sensor=0) if c.name.endswith("/source")]


def get_adapter(output,source,mode,seed,device,epochs,frontend):
    key=mode if frontend=="signal" else frontend+"-"+mode
    group=output/"adapters"/f"{key}-s{seed}"
    group.mkdir(parents=True,exist_ok=True)
    pooled=np.concatenate([c.train for c in source])
    if mode in ("knn","mahalanobis","geometry","geometry-position"):
        pool=torch.as_tensor(pooled,device=device)
        return None,pool.mean((0,1,2)),pool.std((0,1,2)).clamp_min(.08)
    checkpoint=group/"adapter.pt"
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        model=gnl.FactorizedEncoder(len(state["mean"])).to(device)
        model.load_state_dict(state["model"])
        return model.eval(),state["mean"],state["scale"]
    history=[]
    def progress(row):
        history.append(row)
        (group/"progress.json").write_text(json.dumps(row))
        if row["epoch"] in (1,epochs) or row["epoch"]%10==0:
            print(f"{mode} seed {seed} epoch {row['epoch']}/{epochs}: normal validation {row['validation_loss']:.4f}",flush=True)
    model,mean,scale,selected=gnl.fit(source,mode,seed,device,progress,epochs)
    save(group/"history.csv",history)
    torch.save(dict(model=model.state_dict(),mean=mean,scale=scale,selected_epoch=selected),checkpoint)
    return model,mean,scale


def run(output,source,targets,mode,seed,device,epochs,phase,frontend):
    folder=output/"runs"/phase/f"{mode}-s{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"complete").exists():
        return
    model,mean,scale=get_adapter(output,source,mode,seed,device,epochs,frontend)
    name=mode if frontend=="signal" else frontend+"-"+mode
    encode=lambda x:gnl.embed(x,model,mean,scale,device)
    origin,ogr=encode(np.concatenate([c.train[:220] for c in source]))
    source_cal,scgr=encode(np.concatenate([c.calibration[:80] for c in source]))
    reference=gnl.normal_reference(origin,seed)
    known=gnl.components(source_cal,scgr,reference)
    lo,mid,hi=torch.quantile(known,torch.tensor([.25,.5,.75],device=device),dim=0)
    evidence_weights={"geometry-position":[1,0,0,0],"geometry":[1,.22,.12,0],
                      "invariant":[1,.22,.12,0],"selective":[1,.22,.12,0],"relational":[1,.22,.12,.30]}
    w=torch.as_tensor(evidence_weights.get(mode,[1,0,0,0]),device=device,dtype=origin.dtype)
    sc=source_cal.mean(1)
    source_mean,source_spread=sc.mean(0),sc.std(0).clamp_min(.08)
    position=origin.mean(1)
    predicted,measurements,membership,official=[],[],[],[]
    for cohort in targets:
        z,rel=encode(cohort.test)
        train,tr=encode(cohort.train)
        cal,cr=encode(cohort.calibration)
        for shot in SHOTS:
            start=perf_counter()
            indices,normal_cal=take_support(cohort,shot,seed)
            support=train[indices]
            fitted=gnl.adapt(reference,support,.85)
            if mode=="knn":
                bank=torch.cat((position,support.mean(1))) if len(support) else position
                def score(x,g):
                    return torch.cdist(x.mean(1),bank).topk(5,largest=False).values.mean(1).cpu().numpy()
            elif mode=="mahalanobis":
                center=position.mean(0)
                vector=position-center
                covariance=vector.T@vector/len(vector)+.10*vector.var(0).mean()*torch.eye(position.shape[-1],device=device)
                inverse=torch.linalg.inv(covariance)
                if len(support):
                    center=center.lerp(support.mean((0,1)),len(support)/(len(support)+10))
                def score(x,g):
                    d=x.mean(1)-center
                    return ((d@inverse)*d).mean(-1).cpu().numpy()
            else:
                def score(x,g):
                    return (((gnl.components(x,g,fitted)-mid)/(hi-lo).clamp_min(.015))@w/w.sum()).cpu().numpy()
            calibration=score(source_cal,scgr)
            anomaly=score(z,rel)
            p_source=split_conformal(anomaly,calibration)
            p_target=np.full(len(anomaly),np.nan)
            if len(normal_cal):
                p_target=split_conformal(anomaly,score(cal[normal_cal],cr[normal_cal]))
            p_weighted=p_source
            if len(support):
                target_center=support.mean((0,1))
                p_weighted=weighted_conformal(anomaly,calibration,weights(z.mean(1),source_mean,source_spread,target_center),
                                             weights(sc,source_mean,source_spread,target_center))
            controls=dict(source=p_source,covariate=p_weighted)
            if len(normal_cal):
                controls["target"]=p_target
            measured_seconds=perf_counter()-start
            budget="full" if shot<0 else str(shot)
            for policy,pval in controls.items():
                measurements.append(dict(dataset=cohort.dataset,domain=cohort.name,method=name,seed=seed,shots=budget,
                    fit_clips=len(indices),calibration_clips=len(normal_cal),test_clips=len(z),policy=policy,
                    seconds=measured_seconds,**metrics(cohort.labels,anomaly,pval)))
            for file,label,s,p0,p1,p2 in zip(cohort.ids,cohort.labels,anomaly,p_source,p_weighted,p_target,strict=True):
                predicted.append(dict(dataset=cohort.dataset,domain=cohort.name,shots=budget,file=file,label=int(label),
                                      score=float(s),source_p=float(p0),weighted_p=float(p1),
                                      target_p="" if np.isnan(p2) else float(p2)))
            if cohort.test_domains is not None:
                machine,section=cohort.name.rsplit("-",1)
                rows=[dict(label=int(y),score=float(s),domain=d) for y,s,d in
                      zip(cohort.labels,anomaly,cohort.test_domains,strict=True)]
                official.append(dict(machine=machine,section=section,method=name,seed=seed,shots=budget,
                                     clips=len(anomaly),**dcase_metrics(rows,"dcase")))
            for role,ids in (("support",cohort.train_ids[indices]),("calibration",cohort.calibration_ids[normal_cal])):
                membership.extend(dict(dataset=cohort.dataset,domain=cohort.name,shots=budget,role=role,file=file) for file in ids)
    for name,rows in (("metrics",measurements),("predictions",predicted),("split_manifest",membership),("official_eval",official)):
        if rows:
            save(folder/(name+".csv"),rows)
    (folder/"complete").write_text("complete\n")
    print(f"Completed {phase} {mode} seed {seed} across {len(targets)} test domains",flush=True)


def reduce_beats(source,targets,device,seed):
    """Fit one compact audio adapter projection on source normals only."""
    torch.manual_seed(seed)
    source_frames=np.concatenate([c.train[:90].reshape(-1,c.train.shape[-1]) for c in source])
    data=torch.as_tensor(source_frames,device=device)
    center=data.mean(0)
    _,values,basis=torch.pca_lowrank(data-center,q=56,center=False,niter=3)
    basis=basis[:,:48]/values[:48].clamp_min(.05).pow(.2)
    for cohort in source+targets:
        for field in ("train","calibration","test"):
            values=torch.as_tensor(getattr(cohort,field),device=device)
            setattr(cohort,field,((values-center)@basis).cpu().numpy())


def aggregate(output):
    with (output/".publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        summarize_runs(output)


def summarize_runs(output):
    from collections import defaultdict
    samples=defaultdict(list)
    rows=[]
    official=[]
    for folder in sorted((output/"runs").glob("*/*")):
        if (folder/"complete").is_file():
            with (folder/"metrics.csv").open() as f:
                rows.extend(r for r in csv.DictReader(f) if r["dataset"]!="dcase2026-eval")
            if (folder/"official_eval.csv").is_file():
                with (folder/"official_eval.csv").open() as f:
                    official.extend(csv.DictReader(f))
    for row in rows:
        key=tuple(row[k] for k in ("dataset","method","shots","policy"))
        samples[key].append(row)
    summary=[]
    for (dataset,method,shots,policy),values in sorted(samples.items()):
        domains={}
        for v in values:
            domains.setdefault(v["domain"],[]).append(float(v["auroc"]))
        summary.append(dict(dataset=dataset,method=method,shots=shots,policy=policy,
                            domains=len(domains),seeds=len({r["seed"] for r in values}),
                            worst_domain_auc=min(np.mean(v) for v in domains.values()),
                            **{k:float(np.mean([float(r[k]) for r in values])) for k in
                               ("auroc","pauc","auprc","fpr_at_tpr95","fpr05","calibration_error","seconds","fit_clips","calibration_clips")}))
    if summary:
        for filename,values in (("transfer-summary.csv",summary),("transfer-domains.csv",rows)):
            pending=output/(filename+".pending")
            save(pending,values)
            pending.replace(output/filename)
    if official:
        groups=defaultdict(list)
        for row in official:
            for key in ("auc_source","auc_target","pauc"):
                row[key]=float(row[key])
            groups[row["method"],row["seed"],row["shots"]].append(row)
        scores=[dict(method=m,seed=s,shots=k,**dcase_summary(group)) for (m,s,k),group in sorted(groups.items())]
        save(output/"official-gnl-per-machine.csv",official)
        save(output/"official-gnl-scores.csv",scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--phase",required=True)
    p.add_argument("--datasets",nargs="+",required=True)
    p.add_argument("--modes",nargs="+",default=["knn","mahalanobis","geometry-position","geometry","invariant","selective","relational"])
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--epochs",type=int,default=64)
    p.add_argument("--device",default="cuda")
    p.add_argument("--frontend",choices=("signal","beats"),default="signal")
    args=p.parse_args()
    cache=Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/("gnl" if args.frontend=="signal" else "gnl-beats")
    root=Path(os.environ["ACOUSTIC_DATA_ROOT"])
    torch.set_num_threads(2)
    for seed in args.seeds:
        source=training_domains(cache,seed)
        targets=list(dataset_map(cache,root,args.datasets,seed))
        if args.frontend=="beats":
            reduce_beats(source,targets,args.device,seed)
        for mode in args.modes:
            run(args.output,source,targets,mode,seed,args.device,args.epochs,args.phase,args.frontend)
            aggregate(args.output)
