"""Build the Dev ROC, score distribution and frequency evidence diagnostics."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from acoustic_recognition.benchmark_data import sections
from acoustic_recognition.features import select_channels
from acoustic_recognition.models import reference_bank
from lab_data import normal_reference_scores


def read(path,machine=None):
    with path.open(newline="") as f:
        return [r for r in csv.DictReader(f) if machine is None or r["machine"]==machine]


def save(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def frequency_bank(run,data_root,cache_root,output):
    """Reconstruct archived per-band scores and verify their exact role in E6."""
    config=json.loads((run/"config.json").read_text())
    results=[]
    for section in sections(data_root,"dcase2026","dev"):
        cache=cache_root/config["feature"]
        train=select_channels(np.load(cache/(section.key+"-train.npy")),config["channels"])
        test=select_channels(np.load(cache/(section.key+"-test.npy")),config["channels"])
        role={Path(row["file"]).name:row["role"] for row in read(run/"split_manifest.csv",section.machine)}
        fit=[i for i,p in enumerate(section.train) if role[p.name]=="train"]
        val=[i for i,p in enumerate(section.train) if role[p.name]=="validation"]
        domains=np.array([p.name.split("_")[2] for p in section.train])
        state,_=reference_bank.fit(train,fit,domains,config,val)
        test_band=reference_bank.view_scores(test,state,config)
        val_band=reference_bank.view_scores(train[val],state,config)
        expected={r["file"]:float(r["score"]) for r in read(run/"predictions.csv",section.machine)}
        np.testing.assert_allclose(test_band.mean(0),[expected[p.name] for p in section.test],rtol=1e-5,atol=1e-6)
        location=np.median(val_band,axis=1)
        lo,hi=np.quantile(val_band,[.25,.75],axis=1)
        for path,score in zip(section.test,test_band.T,strict=True):
            row=dict(machine=section.machine,file=path.name,domain=path.name.split("_")[2],
                     label=int(path.name.split("_")[4]=="anomaly"))
            row.update({f"band{i+1}":float(v) for i,v in enumerate(score)})
            row.update({f"z_band{i+1}":float(v) for i,v in enumerate((score-location)/np.maximum(hi-lo,1e-8))})
            results.append(row)
    save(output,results)


def chart(run,machine,frequency,out):
    rows=read(run/"predictions.csv")
    machines=sorted({r["machine"] for r in rows})
    scores=np.array([float(r["score"]) for r in rows])
    truth=np.array([int(r["label"]) for r in rows])
    domain=np.array([r["domain"] for r in rows])
    machine_array=np.array([r["machine"] for r in rows])
    selected=machine_array==machine
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.6),layout="constrained")
    axis=axes[0,0]
    colors={"source":"#0072b2","target":"#d55e00"}
    inset=axis.inset_axes([.61,.15,.32,.36])
    for d,c in colors.items():
        mask=selected & ((domain==d) | (truth==1))
        x,y,_=roc_curve(truth[mask],scores[mask])
        auc=roc_auc_score(truth[mask],scores[mask])
        axis.step(x,y,where="post",label=f"{d.capitalize()} AUC {auc:.3f}",color=c)
        inset.step(x,y,where="post",color=c)
    axis.axvspan(0,.1,color="#eef3f5",zorder=-5)
    axis.plot([0,1],[0,1],"--",color="#8796a2",linewidth=.8)
    axis.legend(loc="upper left")
    axis.set(title="Official domain ROC",xlabel="False positive rate",ylabel="True positive rate")
    inset.set(xlim=(0,.1),ylim=(0,1),title="FPR ≤ .10")
    bins=np.histogram_bin_edges(scores[selected],bins=24)
    for label,color in enumerate(("#0072b2","#d55e00")):
        for d,style in (("source","-"),("target","--")):
            group=scores[selected & (domain==d) & (truth==label)]
            axes[0,1].hist(group,bins=bins,histtype="step",density=True,color=color,linestyle=style,
                           linewidth=1.65,label=f"{d.capitalize()} {'anomaly' if label else 'normal'}")
    axes[0,1].set(title="Recording score distributions",xlabel="Archived anomaly score",ylabel="Density")
    axes[0,1].legend(fontsize=8)
    ax=axes[1,0]
    validation=normal_reference_scores(run)
    for i,m in enumerate(machines):
        take=machine_array==m
        ref=scores[take & (truth==0)]
        a,b=np.quantile(ref,[.25,.75])
        scaled=(scores-np.median(ref))/max(b-a,1e-8)
        val=[(float(r["score"])-np.median(ref))/max(b-a,1e-8) for r in validation if r["machine"]==m]
        box=ax.boxplot([val,scaled[take & (truth==0)],scaled[take & (truth==1)]],positions=[i-.23,i,i+.23],widths=.20,
                       patch_artist=True,showfliers=False,manage_ticks=False,medianprops={"color":"#1b2832"})
        for p,c in zip(box["boxes"],("#a4d1aa","#7fc0e3","#f5b88e"),strict=True):
            p.set_facecolor(c)
    ax.legend(handles=[Patch(color=c,label=t) for c,t in zip(("#a4d1aa","#7fc0e3","#f5b88e"),
              ("Normal validation","Test normal","Test anomaly"),strict=True)],loc="upper left",fontsize=8,ncol=3)
    ax.axhline(0,color="#8a97a1",ls="--",linewidth=.9)
    ax.set_xticks(range(len(machines)),machines,rotation=25)
    ax.set(title="Test score overlap by machine",ylabel="Score / test normal IQR, centered")
    ax=axes[1,1]
    band=read(frequency,machine) if frequency.is_file() else []
    if band:
        cols=[f"z_band{i+1}" for i in range(sum(k.startswith("z_band") for k in band[0]))]
        x=np.arange(1,len(cols)+1)
        for d,color in colors.items():
            data=[[float(r[k]) for k in cols] for r in band if r["domain"]==d and r["label"]=="1"]
            normal=[[float(r[k]) for k in cols] for r in band if r["domain"]==d and r["label"]=="0"]
            gap=np.median(data,axis=0)-np.median(normal,axis=0)
            ax.plot(x,gap,"o-",color=color,label=d.capitalize())
        ax.set_xticks(x)
        ax.legend()
    ax.axhline(0,color="#8998a4",ls="--",linewidth=.8)
    ax.set(title="E6 frequency branch separation",xlabel="NA-BEATs band (low → high)",
           ylabel="(Anomaly median − normal median) / validation IQR")
    fig.suptitle(machine+" | "+run.name.split("_",1)[1],fontsize=13,weight="bold")
    fig.savefig(out,dpi=112)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--machine")
    p.add_argument("--frequency",type=Path)
    args=p.parse_args()
    if args.machine:
        chart(args.run,args.machine,args.frequency,args.output)
    else:
        frequency_bank(args.run,Path(os.environ["ACOUSTIC_DATA_ROOT"]),
                       Path(os.environ["ACOUSTIC_FEATURE_CACHE"])/"dcase2026/dev",args.output)
