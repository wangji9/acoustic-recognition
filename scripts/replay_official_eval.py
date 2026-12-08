"""Replay every completed DCASE 2026 Dev configuration on the official Eval split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from acoustic_recognition.benchmark_data import labels_from_names, sections
from acoustic_recognition.evaluation import metrics_for_section, summarize
from acoustic_recognition.fusion import run_fusion
from lab_data import read_csv, read_json
from report_six_directions import save


CLASSICAL={"knn","prototype","local_knn","domain_knn","gaussian","gmm","subspace","operating_state"}
PROVENANCE={"split","pid","id","stage","status","note","keep_checkpoints","device","torch","data_root",
            "error","epochs"}


def trials(root,complete=True):
    result={}
    for path in sorted(root.iterdir()):
        info=read_json(path/"run.json",{})
        if "experiment" not in info or "seed" not in info:
            continue
        if complete and (info.get("status")!="complete" or not (path/"summary.json").is_file()):
            continue
        result[info["experiment"],int(info["seed"])]=path
    return result


def mode(path):
    return read_json(path/"config.json")["model"]


def fusion_options(c):
    return dict(method=c.get("method","equal"),normalization=c.get("normalization","p95"),
                influence=float(c.get("influence",1)),weights=c.get("weights"))


def members(config):
    return [x.split("_",1)[1].rsplit("_s",1)[0] for x in config["members"]]


def training_config(path):
    c=read_json(path/"config.json")
    if c["model"]=="fusion":
        return {**fusion_options(c),"members":members(c),"model":"fusion"}
    # Epoch budget is a training parameter and must match even when run metadata differs.
    return {k:v for k,v in c.items() if k not in PROVENANCE or k=="epochs"}


def available(dev,off,keys,require_same=True):
    if keys not in off:
        return False
    return not require_same or training_config(dev[keys])==training_config(off[keys])


def missing_features(config,cache):
    dependencies=filter(None,[config.get("feature"),config.get("paired_feature"),config.get("teacher_feature")])
    return [name for name in dependencies if len(list((cache/name).glob("*.npy")))<10]


def prime(feature,config,output):
    root=Path(os.environ["ACOUSTIC_DATA_ROOT"])
    cache=Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/"dcase2026/eval"/feature
    import numpy as np
    import torch
    from acoustic_recognition.features import extract
    torch.set_num_threads(2)
    cache.mkdir(parents=True,exist_ok=True)
    for section in sections(root,"dcase2026","eval"):
        for part in ("train","test"):
            dest=cache/f"{section.key}-{part}.npy"
            if dest.is_file():
                continue
            print(f"{feature} | {section.key} | {part}",flush=True)
            tensor=extract(getattr(section,part),feature,torch.device("cuda"),
                           min(16,config.get("feature_batch_size",16)))
            pending=dest.with_suffix(".replay.npy")
            np.save(pending,tensor)
            pending.replace(dest)


def fit_one(dev,key,output,device):
    path=dev[key]
    cfg=read_json(path/"config.json")
    cfg["split"]="eval"
    name,seed=key
    logdir=output/"jobs"
    logdir.mkdir(exist_ok=True)
    config=logdir/f"{name}_s{seed}.json"
    config.write_text(json.dumps(cfg),encoding="utf-8")
    command=[sys.executable,"-u","-m","acoustic_recognition.experiment","run",str(config),
             "--split","eval","--seed",str(seed),"--device",device]
    with config.with_suffix(".log").open("a",encoding="utf-8") as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    print(f"{name} seed {seed}: {'complete' if result.returncode==0 else 'failed'}",flush=True)


@lru_cache(maxsize=1)
def official_labels():
    return labels_from_names("dcase2026","eval",Path.cwd())


@lru_cache(maxsize=2048)
def evaluate_saved(path):
    expected=official_labels()
    rows=defaultdict(list)
    seen=set()
    for row in read_csv(path/"predictions.csv"):
        key=row["machine"],row["file"]
        if key not in expected or key in seen:
            return []
        seen.add(key)
        domain,label=expected[key]
        rows[key[0]].append(dict(domain=domain,label=label,score=float(row["score"])))
    if seen!=set(expected):
        return []
    return [dict(machine=k,**metrics_for_section(v,"dcase")) for k,v in sorted(rows.items())]


def publish(root,output):
    import fcntl
    with (output/".publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        export(root,output)


def export(root,output):
    dev,ev=trials(root/"dev"),trials(root/"eval")
    status=trials(root/"eval",False)
    comparison,detail,coverage=[],[],[]
    per_method=defaultdict(list)
    for (name,seed),path in dev.items():
        used=ev.get((name,seed))
        exact=available(dev,ev,(name,seed))
        summary=read_json(path/"summary.json")
        per_method[name,"Dev"].append(summary)
        got=evaluate_saved(used) if exact else []
        if got:
            measured=summarize(got)
            per_method[name,"Eval"].append(measured)
            detail.extend(dict(method=name,seed=seed,run=used.name,**row) for row in got)
            stage,error="complete",""
        else:
            last=status.get((name,seed))
            info=read_json(last/"run.json",{}) if last else {}
            stage=info.get("status","queued")
            if stage=="complete":
                stage="config mismatch" if not exact else "incomplete official clip list"
            error=str(info.get("error",""))[:300]
        coverage.append(dict(method=name,seed=seed,model=mode(path),dev_run=path.name,
                             eval_run=used.name if got else "",status=stage,error=error))
    for (name,split),rows in sorted(per_method.items()):
        row=dict(method=name,split=split,seeds=len(rows))
        for k in ("omega","auc_source","auc_target","pauc"):
            values=[r[k] for r in rows]
            row[k]=mean(values)
            row[k+"_sd"]=stdev(values) if len(values)>1 else ""
        comparison.append(row)
    for filename,rows in (("all-methods-comparison.csv",comparison),("all-methods-eval-per-machine.csv",detail),
                          ("all-methods-eval-coverage.csv",coverage),
                          ("all-methods-dev.csv",[r for r in comparison if r["split"]=="Dev"]),
                          ("all-methods-eval.csv",[r for r in comparison if r["split"]=="Eval"])):
        if rows:
            temp=output/(filename+".pending")
            save(temp,rows)
            temp.replace(output/filename)
    print(f"Official coverage {len({r['method'] for r in coverage if r['status']=='complete'})} methods, "
          f"{sum(r['status']=='complete' for r in coverage)}/{len(coverage)} seed rows",flush=True)


def replay_fusions(dev,root):
    while True:
        current=trials(root)
        changed=False
        for key,path in dev.items():
            if mode(path)!="fusion" or available(dev,current,key):
                continue
            config=read_json(path/"config.json")
            dependencies=members(config)
            if not all((n,key[1]) in current for n in dependencies):
                continue
            if any((n,key[1]) in dev and not available(dev,current,(n,key[1])) for n in dependencies):
                continue
            try:
                run_fusion(key[0],dependencies,"eval",key[1],**fusion_options(config))
                changed=True
            except (FileNotFoundError,ValueError,KeyError) as exc:
                print(f"{key}: {exc}",flush=True)
        if not changed:
            return


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--phase",choices=("report","cache","cpu","gpu","fusion"),required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    root=Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026"
    dev,ev=trials(root/"dev"),trials(root/"eval")
    cache=Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/"dcase2026/eval"
    pending={key:read_json(path/"config.json") for key,path in dev.items() if not available(dev,ev,key)}
    if args.phase=="cache":
        needed={f:c for c in pending.values() for f in missing_features(c,cache)}
        for feature,config in needed.items():
            try:
                prime(feature,config,args.output)
            except Exception as exc:
                print(f"Feature {feature}: {type(exc).__name__} {exc}",flush=True)
    elif args.phase=="fusion":
        replay_fusions(dev,root/"eval")
    elif args.phase in ("cpu","gpu"):
        is_cpu=args.phase=="cpu"
        keys=[k for k,c in pending.items() if c["model"]!="fusion" and (c["model"] in CLASSICAL)==is_cpu
              and not missing_features(c,cache)]
        print(f"Queued {len(keys)} {args.phase} seed runs",flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for i,_ in enumerate(pool.map(lambda key:fit_one(dev,key,args.output,"cpu" if is_cpu else "cuda"),keys),1):
                if i%25==0:
                    publish(root,args.output)
    publish(root,args.output)
