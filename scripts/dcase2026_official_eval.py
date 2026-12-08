"""Freeze the Dev-selected fusion and score the organizers' 1,000 Eval recordings."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

from acoustic_recognition.benchmark_data import labels_from_names, sections
from acoustic_recognition.evaluation import metrics_for_section, summarize
from acoustic_recognition.fusion import latest, run_fusion
from five_paradigm_study import fits
from lab_data import read_csv
from report_six_directions import save


SEEDS=(42,13711,2026)
METHOD="R6-NormalStability-CyclicStereo"
MEMBERS=("D5-final-cosine-15","NA-BEATs-DomainBalanced-FrequencyKNN-Common35",
         "Control-CyclicSpectrum-StereoLocalDensity","P5-NA-BEATs-DomainStabilityWeightedBands")
RECORDS=(19336329,20151556,20437238)


def official_manifest(output,data_root,project):
    archives=data_root/"DCASE2026-Task2"/"archives"
    files=[]
    for record in RECORDS:
        data=json.loads((archives/f"zenodo-{record}.json").read_text())
        for entry in data["files"]:
            path=archives/entry["key"]
            if path.stat().st_size!=entry["size"]:
                raise ValueError(f"Archive size differs from Zenodo {record}: {path.name}")
            files.append(dict(record=record,title=data["metadata"]["title"],archive=path.name,bytes=entry["size"]))
    save(output/"official-archives.csv",files)
    expected=labels_from_names("dcase2026","eval",project)
    rows=[]
    for split in ("dev","eval"):
        for section in sections(data_root,"dcase2026",split):
            domains=[p.name.split("_")[2] for p in section.train]
            if split=="eval":
                refs=[expected[section.machine,p.name] for p in section.test]
                if len(refs)!=200 or len(section.train)!=1000 or domains.count("target")!=10:
                    raise ValueError(f"Unexpected release membership for {section.machine}")
            else:
                refs=[(p.name.split("_")[2],int(p.name.split("_")[4]=="anomaly")) for p in section.test]
            rows.append(dict(split=split,machine=section.machine,source_train=domains.count("source"),
                             target_train=domains.count("target"),test_normal=sum(y==0 for _,y in refs),
                             test_anomaly=sum(y==1 for _,y in refs),test_clips=len(refs)))
    save(output/"official-dataset-split.csv",rows)
    return expected


def evaluate(output,run_root,expected,workers):
    configs=output/"official-configs"
    configs.mkdir(exist_ok=True)
    folders={}
    for member in MEMBERS:
        reference=latest(run_root/"dev",member,42)
        cfg=json.loads((reference/"config.json").read_text())
        cfg["split"]="eval"
        path=configs/(member+".toml")
        path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k,v in cfg.items() if v is not None and not isinstance(v,dict)))
        folders[member]=path
    root=run_root/"eval"
    fits(root,folders,workers)
    results,per_machine=[],[]
    for seed in SEEDS:
        try:
            run=latest(root,METHOD,seed)
        except FileNotFoundError:
            run=run_fusion(METHOD,MEMBERS,"eval",seed,normalization="iqr",weights=[6,3,3,1])
        group={}
        observed=set()
        for row in read_csv(run/"predictions.csv"):
            key=row["machine"],row["file"]
            domain,label=expected[key]
            observed.add(key)
            group.setdefault(key[0],[]).append(dict(domain=domain,label=label,score=float(row["score"])))
        if observed!=set(expected):
            raise ValueError(f"{run.name} does not score the complete official test list")
        stats=[dict(machine=machine,seed=seed,clips=len(rows),**metrics_for_section(rows,"dcase"))
               for machine,rows in sorted(group.items())]
        per_machine.extend(stats)
        results.append(dict(method=METHOD,seed=seed,run=run.name,**summarize(stats)))
    save(output/"official-fusion-per-machine.csv",per_machine)
    save(output/"official-fusion-seeds.csv",results)
    summary=dict(method=METHOD,seeds=len(results))
    for metric in ("omega","auc_source","auc_target","pauc"):
        values=[row[metric] for row in results]
        summary[metric]=mean(values)
        summary[metric+"_sd"]=stdev(values)
    save(output/"official-fusion-summary.csv",[summary])
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    args.report.mkdir(parents=True,exist_ok=True)
    labels=official_manifest(args.report,Path(os.environ["ACOUSTIC_DATA_ROOT"]),Path(__file__).resolve().parents[1])
    evaluate(args.report,Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026",labels,args.workers)
