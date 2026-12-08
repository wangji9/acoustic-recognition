"""Export Dev run lineage and count the failure mode identified in the spectral viewer."""

import argparse
from collections import defaultdict
from pathlib import Path
import os
import numpy as np

from lab_data import read_csv, read_json
from lab_iterations import PREVIOUS, SEEDS
from report_six_directions import save


def report(root, directory):
    names=set(PREVIOUS)|{p.stem for p in (directory/"configs").glob("*.toml")}
    latest=defaultdict(dict)
    for path in sorted(root.iterdir()):
        info=read_json(path/"run.json",{})
        name,seed=info.get("experiment"),info.get("seed")
        if name in names and seed in SEEDS and info.get("status")=="complete":
            latest[name][seed]=path
    cells=[]
    for name,trials in sorted(latest.items()):
        for seed,path in trials.items():
            for row in read_csv(path/"metrics.csv"):
                fields=("machine","section","clips","auc_source","auc_target","pauc","selected_epoch","trained_epochs","stop_reason","refined_fraction")
                cells.append(dict(method=name,seed=seed,run=path.name,**{k:row.get(k,"") for k in fields}))
    save(directory/"metrics-per-machine-and-seed.csv",cells)
    before="P1-StereoSpectrum-transition_ar-Future"
    after=before+"-ClipDensity-innovation"
    counts=[]
    for seed in SEEDS:
        if seed not in latest[before] or seed not in latest[after]:
            continue
        models=[]
        for path in (latest[before][seed],latest[after][seed]):
            val=defaultdict(list)
            for row in read_csv(path/"validation_scores.csv"):
                val[row["machine"]].append(float(row["score"]))
            limits={m:np.quantile(x,[.05,.95]) for m,x in val.items()}
            models.append({(r["machine"],r["domain"],r["file"],int(r["label"])):
                          (float(r["score"])<limits[r["machine"]][0],float(r["score"])>limits[r["machine"]][1])
                          for r in read_csv(path/"predictions.csv")})
        old,new=models
        groups=defaultdict(list)
        for key,(low,alarm) in old.items():
            machine,domain,_,label=key
            groups[machine,domain,label].append((low,alarm,new[key][1]))
        for (machine,domain,label),rows in sorted(groups.items()):
            low,old_alarm,new_alarm=np.array(rows).T
            counts.append(dict(seed=seed,machine=machine,domain=domain,label=label,clips=len(rows),
                               old_alarms=int(old_alarm.sum()),new_alarms=int(new_alarm.sum()),
                               old_below_p05=int(low.sum()),new_alarms_in_old_below_p05=int((low & new_alarm).sum())))
    if counts:
        save(directory/"forecast-error-audit.csv",counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    report(Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026/dev",args.report)
