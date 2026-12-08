"""Replay every completed DCASE 2026 Dev configuration on the official Eval split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
from statistics import harmonic_mean, mean, stdev
import subprocess
import sys
import numpy as np

from acoustic_recognition.benchmark_data import labels_from_names, sections
from acoustic_recognition.evaluation import metrics_for_section, summarize
from acoustic_recognition.experiment import DEFAULTS
from acoustic_recognition.fusion import run_fusion
from lab_data import catalog, normal_reference_scores, read_csv, read_json, saved_metrics
from report_six_directions import save


CLASSICAL={"knn","prototype","local_knn","domain_knn","gaussian","gmm","subspace","operating_state",
           "transition_ar","transition_diffusion","sequential_bands","intervention_metric","paired_canonical",
           "semantic_experts","conditional_tube","normality_geometry"}
PROVENANCE={"split","pid","id","stage","status","note","keep_checkpoints","device","torch","data_root",
            "error","epochs"}
EVAL_MACHINES=("ToyDrone","ToothBrush","SewingMachine","Sander","BlowerDustCollector")
DEV_MACHINES=("fan","gearboxEmu","bearingEmu","sliderEmu","ToyCarEmu","ToyCar","valveEmu")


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
    return {k:v for k,v in {**DEFAULTS,**c}.items() if k not in PROVENANCE or k=="epochs"}


def available(dev,off,keys,require_same=True):
    if keys not in off:
        return False
    return not require_same or training_config(dev[keys])==training_config(off[keys])


def missing_features(config,cache):
    dependencies=filter(None,[config.get("feature"),config.get("paired_feature"),config.get("teacher_feature")])
    return [name for name in dependencies if any(not (cache/name/f"{machine}-00-{split}.npy").is_file()
                                                  for machine in EVAL_MACHINES for split in ("train","test"))]


def prime(feature,config,device):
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
            def progress(done,total):
                if done and (done%160==0 or done==total):
                    print(f"{feature} | {section.key} | {part} | {done}/{total}",flush=True)
            tensor=extract(getattr(section,part),feature,torch.device(device),
                           min(16,config.get("feature_batch_size",16)),progress)
            pending=dest.with_suffix(f".replay-{os.getpid()}.npy")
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
    with config.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        eval_root=path.parent.parent/"eval"
        for existing in eval_root.glob(f"*_{name}_s{seed}"):
            if read_json(existing/"run.json",{}).get("status")=="complete" and training_config(existing)==training_config(path):
                return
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
    normals=defaultdict(list)
    for row in normal_reference_scores(path):
        normals[row["machine"]].append(float(row["score"]))
    output=[]
    for machine,values in sorted(rows.items()):
        scores=metrics_for_section(values,"dcase")
        decision=dict(f1="",recall="",precision="",threshold="")
        if normals[machine]:
            threshold=float(np.quantile(normals[machine],.95))
            label=np.array([v["label"]==1 for v in values])
            predicted=np.array([v["score"]>threshold for v in values])
            tp=int((label&predicted).sum())
            n_positive=int(label.sum())
            n_predicted=int(predicted.sum())
            decision=dict(threshold=threshold,recall=tp/n_positive,precision=tp/max(1,n_predicted),
                          f1=2*tp/(n_positive+n_predicted))
        output.append(dict(machine=machine,**scores,**decision))
    return output


def joined_leaderboard(output,scores,expected):
    archive=Path.cwd()/"artifacts"
    historical={}
    for meta,path in catalog(archive/"dcase-baseline",archive/"dcase-baseline",archive/"sota-benchmarks",lambda _:False,None):
        if meta["protocol"]=="section" or meta["status"]!="complete":
            continue
        grouped=defaultdict(list)
        for row in saved_metrics(meta,path):
            grouped[row["score"],row["split"].title()].append(row)
        for (backend,split),rows in grouped.items():
            machines=EVAL_MACHINES if split=="Eval" else DEV_MACHINES
            if {r["machine"] for r in rows}!=set(machines):
                continue
            name=f'{meta["experiment"]} / {backend}'
            historical[name]=meta["protocol"]
            scores[name][split].append(rows)
            expected[name]=max(expected[name],len(scores[name][split]))
    variants=[]
    for name,splits in sorted(scores.items()):
        entry={"method":name}
        for split,records in splits.items():
            lists=defaultdict(lambda:defaultdict(list))
            for rows in records:
                for r in rows:
                    auc=harmonic_mean(float(r[k]) for k in ("auc_source","auc_target"))
                    lists[r["machine"]]["auc"].append(auc)
                    for k in ("auc_source","auc_target","pauc","f1","recall","precision"):
                        value=r.get(k,"")
                        if value!="":
                            lists[r["machine"]][k].append(float(value))
            omega=[summarize([{k:float(r[k]) for k in ("auc_source","auc_target","pauc")} for r in rows])["omega"]
                   for rows in records]
            entry[split]={"seeds":len(records),"omega":mean(omega),"omega_sd":stdev(omega) if len(omega)>1 else None,
                          "machines":{m:{k:mean(col) for k,col in row.items()} for m,row in lists.items()}}
        entry["expected"]=expected[name]
        if name in historical:
            entry["archive_protocol"]=historical[name]
        variants.append(entry)
    variants.sort(key=lambda row:(bool(row.get("archive_protocol")),-row.get("Eval",{}).get("omega",-1)))
    pending=output/".leaderboard.json.pending"
    pending.write_text(json.dumps(variants,ensure_ascii=False),encoding="utf-8")
    pending.replace(output/"leaderboard.json")
    for view,fields in (("auc",("auc","pauc")),("domains",("auc_source","auc_target","pauc")),
                        ("threshold",("f1","recall","precision"))):
        columns=[]
        for entry in variants:
            row={"Model":entry["method"],"Protocol":entry.get("archive_protocol","official Eval replay")}
            for split,machines in (("Eval",EVAL_MACHINES),("Dev",DEV_MACHINES)):
                if view=="threshold" and split=="Dev":
                    continue
                block=entry.get(split,{})
                row[f"{split} seeds"]=block.get("seeds",0)
                row[f"{split} Omega (%)"]=100*block["omega"] if "omega" in block else ""
                for machine in machines:
                    for key in fields:
                        val=block.get("machines",{}).get(machine,{}).get(key)
                        row[f"{split} {machine} {key} (%)"]=round(100*val,6) if val is not None else ""
            columns.append(row)
        temp=output/(f".leaderboard-{view}.pending")
        save(temp,columns)
        temp.replace(output/f"leaderboard-{view}.csv")
        latex_leaderboard(output,variants,view,fields)


def latex_leaderboard(output,rows,view,fields):
    """Export a landscape booktabs longtable for the complete running comparison."""
    descriptions={"auc":"AUC and pAUC","domains":"Domain AUC and pooled pAUC",
                  "threshold":"F1, recall and precision at normal-validation P95"}
    abbrev={"auc":"AUC","pauc":"pAUC","auc_source":"AUC S","auc_target":"AUC T",
            "f1":"F1","recall":"Rec.","precision":"Prec."}
    splits=[("Eval",EVAL_MACHINES)]
    if view!="threshold":
        splits.append(("Dev",DEV_MACHINES))
    columns=[]
    top=["Model","Eval seeds"]
    middle=["",""]
    bottom=["",""]
    rules=[]
    pos=3
    for split,machines in splits:
        count=1+len(machines)*len(fields)
        top.append(r"\multicolumn{"+str(count)+r"}{c}{"+split+"}")
        rules.append(r"\cmidrule(lr){"+f"{pos}-{pos+count-1}"+"}")
        middle.append(r"$\Omega$")
        bottom.append("")
        columns.append((split,None,"omega"))
        for machine in machines:
            middle.append(r"\multicolumn{"+str(len(fields))+r"}{c}{"+machine+"}")
            for field in fields:
                columns.append((split,machine,field))
                bottom.append(abbrev[field])
        pos+=count
    nl=r" \\"
    def line(items):
        return " & ".join(items)+nl
    font=r"\tiny" if view=="domains" else r"\scriptsize"
    preamble=[r"% Requires booktabs, longtable, pdflscape.",r"\begin{landscape}",font,r"\setlength{\tabcolsep}{1.5pt}",
              r"\begin{longtable}{@{}p{3.7cm}c"+"r"*len(columns)+r"@{}}",
              r"\caption{DCASE 2026 Task 2. "+descriptions[view]+r" (\%).}"+nl,
              r"\toprule",line(top),"".join(rules),line(middle),line(bottom),r"\midrule",r"\endfirsthead",
              r"\toprule",line(top),"".join(rules),line(middle),line(bottom),r"\midrule",r"\endhead",
              r"\bottomrule",r"\endlastfoot"]
    def escape(name):
        return name.replace("_",r"\_").replace("&",r"\&").replace("%",r"\%")
    lines=[]
    for row in rows:
        values=[escape(row["method"]),str(row.get("Eval",{}).get("seeds",0))+"/"+str(row["expected"])]
        for split,machine,field in columns:
            block=row.get(split,{})
            val=block.get(field) if machine is None else block.get("machines",{}).get(machine,{}).get(field)
            values.append("--" if val is None else f"{100*val:.2f}")
        lines.append(line(values))
    temp=output/f".leaderboard-{view}.tex.pending"
    temp.write_text("\n".join(preamble+lines+[r"\end{longtable}",r"\end{landscape}"])+"\n",encoding="utf-8")
    temp.replace(output/f"leaderboard-{view}.tex")


def publish(root,output):
    with (output/".publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        export(root,output)


def export(root,output):
    dev,ev=trials(root/"dev"),trials(root/"eval")
    status=trials(root/"eval",False)
    comparison,detail,coverage=[],[],[]
    per_method=defaultdict(list)
    leaderboard=defaultdict(lambda:defaultdict(list))
    expected_seeds=defaultdict(int)
    for (name,seed),path in dev.items():
        used=ev.get((name,seed))
        exact=available(dev,ev,(name,seed))
        summary=read_json(path/"summary.json")
        per_method[name,"Dev"].append(summary)
        leaderboard[name]["Dev"].append(list(read_csv(path/"metrics.csv")))
        expected_seeds[name]+=1
        got=evaluate_saved(used) if exact else []
        if got:
            measured=summarize(got)
            per_method[name,"Eval"].append(measured)
            leaderboard[name]["Eval"].append(got)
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
    joined_leaderboard(output,leaderboard,expected_seeds)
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
    p.add_argument("--feature",nargs="+")
    p.add_argument("--cache-device",default="cuda")
    p.add_argument("--reverse",action="store_true")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    root=Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026"
    dev,ev=trials(root/"dev"),trials(root/"eval")
    cache=Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/"dcase2026/eval"
    pending={key:read_json(path/"config.json") for key,path in dev.items() if not available(dev,ev,key)}
    if args.phase=="cache":
        needed={f:c for c in pending.values() for f in missing_features(c,cache)}
        if args.feature:
            needed={k:c for k,c in needed.items() if k in args.feature}
        for feature,config in needed.items():
            try:
                prime(feature,config,args.cache_device)
            except Exception as exc:
                print(f"Feature {feature}: {type(exc).__name__} {exc}",flush=True)
    elif args.phase=="fusion":
        replay_fusions(dev,root/"eval")
    elif args.phase in ("cpu","gpu"):
        is_cpu=args.phase=="cpu"
        keys=[k for k,c in pending.items() if c["model"]!="fusion" and (c["model"] in CLASSICAL)==is_cpu
              and not missing_features(c,cache) and (not args.feature or c.get("feature") in args.feature)]
        if args.reverse:
            keys.reverse()
        print(f"Queued {len(keys)} {args.phase} seed runs",flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for i,_ in enumerate(pool.map(lambda key:fit_one(dev,key,args.output,"cpu" if is_cpu else "cuda"),keys),1):
                if i%25==0:
                    publish(root,args.output)
    publish(root,args.output)
