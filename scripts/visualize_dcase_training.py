"""Read-only training dashboard, loss charts and verified DCASE metric exports."""
import argparse
import csv
import fcntl
import html
import io
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_curve
from summarize_dcase_baseline import (BASELINE, WORK, SCORES, calculate, eval_labels,
    filename_label, only, read_values, require, validate_roc, validate_training)

FIELDS = ("loss", "val_loss", "recon_loss", "recon_loss_source", "recon_loss_target")
METRICS = ("AUC","precision","recall","F1","AUCsource","AUCtarget","pAUC","pAUCsource","pAUCtarget",
    "precision_source","recall_source","F1_source","precision_target","recall_target","F1_target")
BLUE, ORANGE = "#1769aa", "#dc6a24"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
    "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18})
torch.set_num_threads(1)


def text(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(value, encoding="utf-8")
    os.replace(temp, path)


def csv_file(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    text(path, stream.getvalue())


def figure(fig, path):
    temp = path.with_name(path.name + ".tmp")
    fig.savefig(temp, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    os.replace(temp, path)


def config():
    result = []
    for mode in ("dev", "eval"):
        cfg = yaml.safe_load((BASELINE/"datasets"/f"machine_type_2026_{mode}.yaml").read_text())
        result.extend((mode, name) for name in cfg["DCASE2026T2"]["machine_type"])
    require(len(result) == 12, "Expected 12 configured machines")
    return result


def name(mode, machine):
    suffix = "_Eval" if mode == "eval" else ""
    return f"DCASE2023T2-AE_DCASE2026T2{machine}_id(0_){suffix}_seed13711"


def active(epochs):
    result = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc/"cmdline").read_bytes().decode(errors="replace").split(chr(0))
            if not any(a.endswith("/train.py") or a == "train.py" for a in argv):
                continue
            if int(argv[argv.index("--epochs")+1]) == epochs:
                machine = argv[argv.index("--dataset")+1].removeprefix("DCASE2026T2")
                result[machine] = {"pid":int(proc.name),"scoring":"--test_only" in argv}
        except (OSError, ValueError, IndexError):
            pass
    return result


def losses(path):
    if not path.is_file():
        return [], []
    reader = csv.DictReader(io.StringIO(path.read_text()))
    if tuple(reader.fieldnames or ()) != FIELDS:
        return [], ["Unexpected training loss columns"]
    result, warnings = [], []
    for epoch, row in enumerate(reader, 1):
        try:
            vals = {key:float(row[key]) for key in FIELDS}
            require(all(math.isfinite(v) for v in vals.values()), "nonfinite loss")
            result.append({"epoch":epoch, **vals})
        except (ValueError, TypeError, KeyError, RuntimeError):
            warnings.append(f"Skipped incomplete loss row {epoch}")
            break
    return result, warnings


def completion_signature(run, mode, machine):
    # Invalidate verified results whenever a completed artifact changes.
    paths = [
        run/"machine-logs"/f"{mode}-{machine}.ok",
        run/"models/saved_model/baseline"/f"{name(mode,machine)}.pth",
        run/"models/checkpoint/baseline"/name(mode,machine)/"checkpoint.tar",
        run/"logs/baseline"/name(mode,machine)/"log.csv",
    ]
    for score in SCORES:
        directory = run/"results"/f"{mode}_data"/f"baseline_{score}"
        paths.append(only(directory.glob(
            f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"), "score CSV"))
        paths.append(only(directory.glob(
            f"decision_result_DCASE2026T2{machine}_section_00_test_*.csv"), "decision CSV"))
        if mode == "dev":
            paths.append(only(directory.glob(
                f"result_DCASE2026T2{machine}_test_*_roc.csv"), "ROC CSV"))
    signature = []
    for path in paths:
        info = path.stat()
        signature.append((str(path), info.st_mtime_ns, info.st_size))
    return tuple(signature)


def completed(run, mode, machine, epochs, labels, history):
    require(len(history) == epochs, f"Expected {epochs} loss rows, got {len(history)}")
    # Share strict CSV/checkpoint/model validation with the final summary.
    validate_training(run, mode, machine, epochs)
    model = run/"models/saved_model/baseline"/f"{name(mode,machine)}.pth"
    weights = torch.load(model, map_location="cpu", weights_only=True)
    require(tuple(weights["encoder.0.weight"].shape) == (128,640), "Unexpected input")
    require(tuple(weights["encoder.12.weight"].shape) == (8,128), "Unexpected bottleneck")
    require(tuple(weights["decoder.12.weight"].shape) == (640,128), "Unexpected output")
    inputs = WORK/"data/dcase2026t2"/f"{mode}_data/raw"/machine
    expected = {p.name for p in (inputs/"test").glob("*.wav") if p.is_file()}
    require(len(expected)==200, "Expected 200 input test WAVs")
    lab = {p:filename_label(p) for p in expected} if mode=="dev" else labels[machine]
    result, plots = [], []
    for score in SCORES:
        directory = run/"results"/f"{mode}_data"/f"baseline_{score}"
        score_path = only(directory.glob(f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"),"score CSV")
        dec_path = only(directory.glob(f"decision_result_DCASE2026T2{machine}_section_00_test_*.csv"),"decision CSV")
        vals = read_values(score_path, expected)
        decisions = read_values(dec_path, expected, decisions=True)
        metrics = calculate(vals, decisions, lab)
        if mode=="dev":
            roc_path = only(directory.glob(f"result_DCASE2026T2{machine}_test_*_roc.csv"),"ROC CSV")
            validate_roc(roc_path, metrics)
        row = {"mode":mode,"machine":machine,"score":score,"epochs":epochs,"samples":200,"validated":True,**metrics}
        result.append(row)
        plots.append((row, vals, lab))
    return result, plots


def loss_axis(ax, state, detail=False):
    rows = state["losses"][1:] if detail else state["losses"]
    if rows:
        x = [r["epoch"] for r in rows]
        ax.plot(x,[r["loss"] for r in rows],c=BLUE,label="Train",lw=1.6)
        ax.plot(x,[r["val_loss"] for r in rows],c=ORANGE,label="Validation",lw=1.6)
        ax.legend(frameon=False,fontsize=7)
    else:
        ax.text(.5,.5,"Waiting for completed epochs",ha="center",va="center",transform=ax.transAxes,color="#7a8795")
    ax.set_title(f'{state["mode"]} / {state["machine"]} | {state["epochs"]}/{state["target_epochs"]}',loc="left",fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")


def loss_charts(out, states, epochs, cache):
    def curve_signature(state):
        return tuple(tuple(row[key] for key in ("epoch",*FIELDS)) for row in state["losses"])
    sig = tuple((s["mode"],s["machine"],curve_signature(s),s["status"]) for s in states)
    if cache.get("overview") == sig:
        return
    for detail, filename in ((False,"loss-overview.png"),(True,"loss-overview-detail.png")):
        fig, axes = plt.subplots(4,3,figsize=(16,13))
        for ax,s in zip(axes.flat,states):
            loss_axis(ax,s,detail)
        suffix = "epochs 2 onward" if detail else "including epoch 1"
        fig.suptitle(f"DCASE 2026 AE | target {epochs} epochs | {suffix}",x=.04,ha="left",fontsize=17)
        fig.text(.04,.935,"Blue: train MSE. Orange: validation MSE. Empty panels are queued machines.",color="#526174")
        fig.tight_layout(rect=(0,0,1,.92),h_pad=2.4,w_pad=1.8)
        figure(fig,out/filename)
    for s in states:
        key = (s["mode"],s["machine"])
        curve = curve_signature(s)
        if cache.get(key) == curve:
            continue
        fig,axes = plt.subplots(1,2,figsize=(10,3.4))
        loss_axis(axes[0],s)
        loss_axis(axes[1],s,True)
        axes[0].set_title("Including epoch 1",loc="left")
        axes[1].set_title("Detail: epochs 2 onward",loc="left")
        fig.suptitle(f'{s["mode"]} / {s["machine"]} | {s["epochs"]}/{epochs} epochs')
        fig.tight_layout(rect=(0,0,1,.91))
        figure(fig,out/f'loss-{s["mode"]}-{s["machine"]}.png')
        cache[key] = curve
    cache["overview"] = sig


def result_charts(out, row, vals, lab):
    names = sorted(vals)
    x = np.array([vals[n] for n in names])
    y = np.array([lab[n][1] for n in names])
    domain = np.array([lab[n][0] for n in names])
    stem = f'{row["mode"]}-{row["machine"]}-{row["score"]}'
    title = f'{row["mode"]} / {row["machine"]} | {row["score"]} | {row["epochs"]} epochs'
    fig,axes = plt.subplots(1,2,figsize=(10,3.5))
    for ax,d in zip(axes,("source","target")):
        mask = domain==d
        bins = np.histogram_bin_edges(x[mask],bins=15)
        ax.hist(x[mask & (y==0)],bins=bins,color=BLUE,alpha=.65,label="Normal")
        ax.hist(x[mask & (y==1)],bins=bins,color=ORANGE,alpha=.6,label="Anomaly")
        ax.set_title(d,loc="left")
        ax.set_xlabel("Anomaly score")
        ax.set_ylabel("Clips")
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0,0,1,.91))
    figure(fig,out/f"scores-{stem}.png")
    fig,ax = plt.subplots(figsize=(5.5,4.3))
    for d,c in (("source",BLUE),("target",ORANGE)):
        mask = (domain==d) | (y==1)
        fpr,tpr,_ = roc_curve(y[mask],x[mask])
        ax.plot(fpr,tpr,c=c,lw=1.8,label=f'{d}: AUC {row["AUC"+d]:.3f}')
    ax.plot([0,1],[0,1],ls="--",c="#9da8b6",lw=1)
    ax.axvspan(0,.1,color="#e8f0f8",alpha=.7,label=f'pAUC {row["pAUC"]:.3f} (all 200, FPR<=0.1)')
    ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02))
    ax.set_title(title,loc="left",fontsize=10)
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    fig.tight_layout()
    figure(fig,out/f"roc-{stem}.png")


def harmonic(values):
    values = np.asarray(list(values), dtype=float)
    require(values.size > 0 and np.isfinite(values).all(), "Cannot average missing/nonfinite metrics")
    return float(values.size / np.sum(1.0 / np.maximum(values, np.finfo(float).eps)))


def dataset_title(mode, domain=None):
    result = "Development Dataset" if mode == "dev" else "Evaluation Dataset"
    return result + (f" in {domain.title()} Domain" if domain else "")


DOMAIN_FIELDS = ("AUC", "pAUC_overall", "precision", "recall", "F1")
DOMAIN_EXPORT_FIELDS = ("mode", "score", "domain", "machine", *DOMAIN_FIELDS,
                        "pAUC_domain_supplementary", "value_scale")
OFFICIAL_FIELDS = ("AUCsource_hmean", "AUCtarget_hmean", "pAUC_overall_hmean", "official_score")


def domain_metrics(rows, mode, score, domain):
    selected = [r for r in rows if r["mode"] == mode and r["score"] == score]
    result = []
    for r in selected:
        result.append({"mode": mode, "score": score, "domain": domain, "machine": r["machine"],
            "AUC": r["AUC" + domain], "pAUC_overall": r["pAUC"],
            "precision": r["precision_" + domain], "recall": r["recall_" + domain],
            "F1": r["F1_" + domain], "pAUC_domain_supplementary": r["pAUC" + domain],
            "value_scale": "0..1"})
    if result:
        mean = {"mode": mode, "score": score, "domain": domain, "machine": "Harmonic mean", "value_scale": "0..1"}
        for field in (*DOMAIN_FIELDS, "pAUC_domain_supplementary"):
            mean[field] = harmonic(r[field] for r in result)
        result.append(mean)
    return result


def official_summaries(rows):
    expected = {mode: sum(m == mode for m, _ in config()) for mode in ("dev", "eval")}
    summaries = []
    for mode in ("dev", "eval"):
        for score in SCORES:
            selected = [r for r in rows if r["mode"] == mode and r["score"] == score]
            if not selected:
                continue
            n = len(selected)
            merged = [r[key] for r in selected for key in ("AUCsource", "AUCtarget", "pAUC")]
            partial = n != expected[mode]
            summaries.append({"mode": mode, "score": score, "seed": 13711, "machines": n,
                "expected_machines": expected[mode], "partial": partial,
                "AUCsource_hmean": harmonic(r["AUCsource"] for r in selected),
                "AUCtarget_hmean": harmonic(r["AUCtarget"] for r in selected),
                "pAUC_overall_hmean": harmonic(r["pAUC"] for r in selected),
                "official_score": harmonic(merged),
                "scope": "partial completed machines" if partial else f"all {expected[mode]} machines in {mode}",
                "value_scale": "0..1"})
    return summaries


def metric_table_html(rows):
    fields = ("machine", *DOMAIN_FIELDS)
    titles = ("Machine", "AUC (%)", "pAUC overall (%)", "Precision (%)", "Recall (%)", "F1 (%)")
    head = "".join(f"<th>{html.escape(v)}</th>" for v in titles)
    body = []
    for row in rows:
        cells = [html.escape(row["machine"])] + [f'{100*row[key]:.2f}' for key in DOMAIN_FIELDS]
        css = ' class="harmonic"' if row["machine"] == "Harmonic mean" else ""
        body.append(f"<tr{css}>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return '<div class="scroll"><table><thead><tr>' + head + '</tr></thead><tbody>' + "".join(body) + "</tbody></table></div>"


def official_table_html(summaries):
    head = ("Dataset", "Score function", "Machines", "Harmonic mean (AUC, source) (%)", "Harmonic mean (AUC, target) (%)",
            "Harmonic mean (pAUC, overall) (%)", "Official score (%)")
    body = []
    for row in summaries:
        score = f'{row["score"]}' + (" (partial)" if row["partial"] else "")
        vals = [dataset_title(row["mode"]), score, f'{row["machines"]}/{row["expected_machines"]}']
        vals += [f'{100*row[k]:.2f}' for k in OFFICIAL_FIELDS]
        body.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in vals) + "</tr>")
    return '<div class="scroll"><table><tr>' + "".join(f"<th>{html.escape(v)}</th>" for v in head) + "</tr>" + "".join(body) + "</table></div>"


def standalone_metrics(title, content):
    style = """body{font:14px/1.5 system-ui,Segoe UI,sans-serif;margin:0;color:#17212f;background:#f4f6f8}
main{max-width:1480px;margin:auto;padding:24px}h1{font-size:27px}h2{margin-top:28px}h3{margin-top:24px}
a{color:#175b94}img{max-width:100%;display:block}.meta{color:#536274}.scroll{overflow:auto}
table{border-collapse:collapse;background:white;width:100%;font-size:12px}th,td{padding:8px;border-bottom:1px solid #dce4eb;text-align:left;white-space:nowrap}
th{background:#edf1f5}.harmonic{font-weight:bold;background:#eaf1f7}
.domain-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.domain-panel{min-width:0;background:white;border:1px solid #d8dee6;padding:12px}.domain-panel h3{margin:0 0 12px}
.domain-group-title{margin-top:30px}details{margin:16px 0;background:white;border:1px solid #d8dee6;padding:12px}
@media(max-width:1050px){.domain-columns{grid-template-columns:1fr}}@media(max-width:600px){main{padding:12px}}"""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        + '<title>' + html.escape(title) + '</title><style>' + style
        + '</style></head><body><main><p><a href="index.html#official-metrics">Training dashboard</a> | '
        '<a href="metrics-official.html">All domain metrics</a> | <a href="official-score-summary.html">Official score summary</a></p>'
        + '<h1>' + html.escape(title) + '</h1>' + content + '</main></body></html>')


def metric_exports(out, rows, summaries):
    all_domains = []
    sections = []
    for mode in ("dev", "eval"):
        for score in SCORES:
            for domain in ("source", "target"):
                subset = domain_metrics(rows, mode, score, domain)
                all_domains.extend(subset)
                stem = f"metrics-{mode}-{score}-{domain}"
                csv_file(out / f"{stem}.csv", subset, DOMAIN_EXPORT_FIELDS)
                percent = [{**r, **{k: r[k]*100 for k in (*DOMAIN_FIELDS, "pAUC_domain_supplementary")},
                            "value_scale": "percent"} for r in subset]
                csv_file(out / f"{stem}-percent.csv", percent, DOMAIN_EXPORT_FIELDS)
                sections.append(f'<section class="domain-panel" data-mode="{mode}" data-score="{score}"><h3>{dataset_title(mode,domain)}</h3>'
                    + metric_table_html(subset)
                    + f'<p class="meta"><a href="{stem}.csv">Raw CSV (0..1)</a> | '
                      f'<a href="{stem}-percent.csv">Percent CSV</a>. '
                      'pAUC is the overall pAUC shared by source/target in the official table.</p></section>')
    csv_file(out/"metrics-by-domain.csv", all_domains, DOMAIN_EXPORT_FIELDS)
    percent = [{**r, **{k: r[k]*100 for k in (*DOMAIN_FIELDS, "pAUC_domain_supplementary")},
                "value_scale": "percent"} for r in all_domains]
    csv_file(out/"metrics-by-domain-percent.csv", percent, DOMAIN_EXPORT_FIELDS)
    official_fields = ("mode", "score", "seed", "machines", "expected_machines", "partial",
                       *OFFICIAL_FIELDS, "scope", "value_scale")
    csv_file(out/"official-score-summary.csv", summaries, official_fields)
    csv_file(out/"official-score-summary-percent.csv",
        [{**r, **{k:r[k]*100 for k in OFFICIAL_FIELDS}, "value_scale":"percent"} for r in summaries], official_fields)
    official_html = ('<h2>Official score summary</h2>'
        '<p>Source AUC, target AUC and overall pAUC are first computed per machine. '
        'The official score is the harmonic mean of all three values over all machines '
        'within one dataset and one score function. Percentages are shown with two decimals. '
        'Raw CSV values remain on the 0..1 scale. No development/evaluation pooling.</p>'
        + official_table_html(summaries)
        + '<p class="meta"><a href="official-score-summary.csv">Official score raw CSV</a> | '
        '<a href="official-score-summary-percent.csv">Percent CSV</a> | '
        '<a href="official-score-summary.png">Summary PNG</a></p>'
        '<p class="meta">Single seed 13711. MSE and MAHALA are both official baseline modes; '
        'MSE is the YAML default. These rows are this run, not published multi-run means. '
        'AUC(all), domain-only pAUC and precision/recall/F1 do not enter the official score. '
        'Harmonic means use max(value, float64 epsilon), following the official evaluator.</p>'
        '<p class="meta">Official evaluator cross-check: 132 values matched, maximum absolute difference 2.22e-16. <a href="official-evaluator-audit/comparison.json">Comparison JSON</a> | <a href="official-evaluator-audit/stdout.log">Official evaluator output</a></p>')
    text(out/"official-score-summary.html", standalone_metrics("Official score summary",official_html))
    supplement = ('<details><summary>Supplementary domain-only pAUC (not used in official score)</summary>'
        '<p>pAUC_domain_supplementary uses only that domain’s clips. It differs from the '
        'shared overall pAUC shown in the official source/target tables. '
        'These values are retained in metrics-by-domain.csv and metrics.csv.</p><div class="scroll"><table>'
        '<tr><th>Dataset</th><th>Score</th><th>Domain</th><th>Machine</th><th>Domain-only pAUC (%)</th></tr>'
        + "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in
            (r["mode"],r["score"],r["domain"],r["machine"],f'{100*r["pAUC_domain_supplementary"]:.2f}')) + "</tr>" for r in all_domains)
        + "</table></div></details>")
    paired_sections = []
    for index in range(0,len(sections),2):
        mode,score = [(m,v) for m in ("dev","eval") for v in SCORES][index//2]
        paired_sections.append(f'<h3 class="domain-group-title">{dataset_title(mode)} — {score}</h3>'
            + '<div class="domain-columns">' + "".join(sections[index:index+2]) + '</div>')
    fragment = (official_html + '<img src="official-score-summary.png" alt="Official score summary">' \
        + '<h2>Official-style domain tables</h2><p>Each table contains one dataset, one score function, '
          'and one domain. AUC uses that domain’s normal clips plus all anomalies; precision, recall and '
          'F1 use only clips in that domain. The pAUC column uses all test clips.</p>' \
        + "".join(paired_sections) + '<img src="metrics-completed.png" alt="Domain metric panels">' + supplement)
    text(out/"metrics-official-fragment.html", fragment)
    text(out/"metrics-official.html", standalone_metrics("DCASE 2026 official-style metrics",fragment))
    return fragment


def metric_chart(out, rows, summaries, epochs, complete):
    fig, axes = plt.subplots(2,2,figsize=(17,14))
    for row_idx, mode in enumerate(("dev","eval")):
        for col_idx, domain in enumerate(("source","target")):
            ax = axes[row_idx,col_idx]
            ax.axis("off")
            cell_text, hmean_indices = [], []
            for score in SCORES:
                subset = domain_metrics(rows,mode,score,domain)
                for entry in subset:
                    if entry["machine"]=="Harmonic mean":
                        hmean_indices.append(len(cell_text)+1)
                    cell_text.append([entry["machine"],score]+[f'{100*entry[k]:.2f}' for k in DOMAIN_FIELDS])
            if cell_text:
                tab = ax.table(cellText=cell_text,
                    colLabels=["Machine","Method","AUC","pAUC*","Precision","Recall","F1"],
                    colWidths=[.28,.12,.12,.12,.12,.12,.12],
                    cellLoc="right",colLoc="center",bbox=[0,0,1,.88])
                tab.auto_set_font_size(False)
                tab.set_fontsize(8)
                for (r,c), cell in tab.get_celld().items():
                    cell.set_edgecolor("#d9e1e8")
                    cell.set_linewidth(.5)
                    if r==0:
                        cell.set_facecolor("#e7eef7")
                        cell.set_text_props(weight="bold")
                    elif r in hmean_indices:
                        cell.set_facecolor("#eaf1f7")
                        cell.set_text_props(weight="bold")
                    elif r%2==0:
                        cell.set_facecolor("#f8fafc")
                    if c in (0,1):
                        cell.set_text_props(ha="left")
            else:
                ax.text(.5,.5,"No completed score sets",ha="center",va="center")
            ax.set_title(dataset_title(mode,domain),loc="left",fontsize=12,pad=12)
    fig.suptitle(f"DCASE 2026 verified metrics (%) | {complete}/12 machines | {epochs} epochs",
                 x=.03,ha="left",fontsize=18)
    fig.text(.03,.025,"* pAUC is overall, shared across source/target as in the official tables. "
             "AUC uses domain-normal + all anomalies. Harmonic mean is across machines.",fontsize=10)
    fig.tight_layout(rect=(.01,.05,.99,.95),h_pad=3,w_pad=2)
    figure(fig,out/"metrics-completed.png")

    fig,ax = plt.subplots(figsize=(14,3.8))
    ax.axis("off")
    cells = [[dataset_title(r["mode"]),r["score"],f'{r["machines"]}/{r["expected_machines"]}']
             + [f'{100*r[k]:.2f}' for k in OFFICIAL_FIELDS] for r in summaries]
    if cells:
        tab=ax.table(cellText=cells,colLabels=["Dataset","Method","Machines","Hmean AUC\nsource",
            "Hmean AUC\ntarget","Hmean pAUC\noverall","Official score"],
            colWidths=[.22,.09,.09,.15,.15,.15,.15],cellLoc="center",bbox=[0,.2,1,.65])
        tab.auto_set_font_size(False);tab.set_fontsize(11)
        for (r,c),cell in tab.get_celld().items():
            cell.set_edgecolor("#d9e1e8")
            cell.set_linewidth(.7)
            if r==0:
                cell.set_facecolor("#e7eef7");cell.set_text_props(weight="bold")
            elif r%2==0:
                cell.set_facecolor("#f8fafc")
            if c==6:
                cell.set_text_props(weight="bold",color="#145b8f")
    ax.set_title("Official score components (%) | source AUC + target AUC + overall pAUC",
                 loc="left",fontsize=15,weight="bold",pad=12)
    fig.text(.035,.08,"Each row is one dataset / one method / seed 13711. "
             "Official score = harmonic mean of all three metrics over that dataset's machines.",fontsize=10)
    fig.tight_layout()
    figure(fig,out/"official-score-summary.png")



def telemetry(jobs):
    result = {"timestamp":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")}
    try:
        proc = subprocess.run(["nvidia-smi","--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits"],capture_output=True,text=True,check=True,timeout=4)
        fields = next(csv.reader(io.StringIO(proc.stdout)))
        result.update(gpu_name=fields[0].strip(),gpu_utilization_pct=float(fields[1]),
            gpu_memory_used_mib=float(fields[2]),gpu_memory_total_mib=float(fields[3]),gpu_power_w=float(fields[4]))
    except (OSError,ValueError,StopIteration,subprocess.SubprocessError):
        result["gpu_error"] = "GPU telemetry unavailable"
    processes = []
    pids = [str(job["pid"]) for job in jobs.values()]
    if pids:
        try:
            proc = subprocess.run(["ps", "-p", ",".join(pids), "-o", "pid=,pcpu=,rss="],
                                  capture_output=True, text=True, timeout=3)
            for line in proc.stdout.splitlines():
                pid, cpu, rss = line.split()
                processes.append({"pid":int(pid), "cpu_percent_since_start":float(cpu),
                                  "rss_mib":round(int(rss)/1024,2)})
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    result["processes"] = processes
    result["training_process_count"] = len(processes)
    result["training_cpu_percent_since_start"] = round(sum(p["cpu_percent_since_start"] for p in processes),2)
    result["training_rss_mib"] = round(sum(p["rss_mib"] for p in processes),2)
    return result


def dashboard(out, snapshot):
    e = html.escape
    cards, table = [], []
    for s in snapshot["machines"]:
        latest = s["losses"][-1] if s["losses"] else None
        value = f'{latest["loss"]:.5f} / {latest["val_loss"]:.5f}' if latest else "--"
        label = s["status"].replace("_"," ").title()
        image = f'loss-{s["mode"]}-{s["machine"]}.png'
        warnings = "; ".join(s["warnings"])
        cards.append(f'<article><div class="line"><b>{e(s["machine"])}</b><span class="{s["status"]}">{label}</span></div><p>{s["mode"].upper()} | {s["epochs"]}/{s["target_epochs"]} epochs | train / val: {value}</p><p>{e(warnings)}</p><a href="{image}"><img src="{image}" alt="loss curve"></a></article>')
        table.append(f'<tr><td>{s["mode"]}</td><td>{e(s["machine"])}</td><td>{label}</td><td>{s["epochs"]}/{s["target_epochs"]}</td><td>{value}</td><td>{e(warnings)}</td></tr>')
    metric_table, result_images = [], []
    for r in snapshot["metrics"]:
        metric_table.append("<tr>"+"".join(f"<td>{e(str(r[k])) if k in ('mode','machine','score') else format(r[k],'.4f')}</td>" for k in ("mode","machine","score",*METRICS))+"</tr>")
        stem = f'{r["mode"]}-{r["machine"]}-{r["score"]}'
        result_images.append(f'<details><summary>{e(stem)}: score distributions and ROC</summary><div class="plots"><img src="scores-{stem}.png"><img src="roc-{stem}.png"></div></details>')
    warning_html = "".join(f"<p>{e(w)}</p>" for w in snapshot["warnings"])
    resource = snapshot["resources"]
    gpu = f'{resource.get("gpu_name","GPU")}: {resource.get("gpu_utilization_pct","--")}% | {resource.get("gpu_memory_used_mib","--")} MiB | CPU across training tasks: {resource.get("training_cpu_percent_since_start","--")}% (since start)'
    command = f'/home/wangji/wangji/envs/torch/bin/python scripts/visualize_dcase_training.py --epochs {snapshot["target_epochs"]} --watch --interval 60'
    html_doc = """<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DCASE 2026 training</title><style>
body{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:0;color:#17212f;background:#f4f6f8}main{max-width:1480px;margin:auto;padding:24px}h1{margin:0;font-size:27px}h2{margin:26px 0 12px}.meta{color:#536274;margin:8px 0 14px}.actions a,button{display:inline-block;border:1px solid #c5ced8;border-radius:5px;padding:6px 10px;margin:3px;text-decoration:none;color:#174f80;background:white}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}article{padding:12px;background:white;border:1px solid #d8dee6;border-radius:5px;min-width:0}article p{font-size:12px;color:#536274;margin:6px 0}.line{display:flex;justify-content:space-between;gap:8px}.line span{font-size:11px;border-radius:10px;background:#e7ebef;padding:3px 8px}.line .complete{background:#dff1e4;color:#215d34}.line .training,.line .scoring{background:#fff0d9;color:#8a4e07}img{max-width:100%;display:block}table{border-collapse:collapse;background:white;width:100%;font-size:12px}th,td{padding:7px;border-bottom:1px solid #e0e5ea;text-align:left;white-space:nowrap}th{background:#edf1f5}.domain-columns{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.domain-panel{min-width:0;background:#fff;border:1px solid #d8dee6;padding:12px}.domain-panel h3{margin:0 0 12px}.domain-group-title{margin-top:30px}@media(max-width:1050px){.domain-columns{grid-template-columns:1fr}}.scroll{overflow:auto}.harmonic{font-weight:bold;background:#eaf1f7}h3{margin-top:24px}.notice{padding:10px 12px;background:#fff3d8;border-left:3px solid #d49a27}.plots{display:grid;grid-template-columns:1fr 1fr;gap:10px;background:white}details{margin:12px 0;background:white;border:1px solid #d8dee6;padding:10px}pre{overflow:auto;background:#e9eef3;padding:10px}@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}}@media(max-width:600px){main{padding:12px}.grid,.plots{grid-template-columns:1fr}}
</style></head><body><main>"""
    html_doc += f'<h1>DCASE 2026 AE training</h1><div class="meta">Target {snapshot["target_epochs"]} epochs | {snapshot["completed_machines"]}/12 machines complete | Updated {e(snapshot["updated"])}<br>{e(gpu)}</div>'
    html_doc += '<div class="notice">Metrics include completed, verified machines only. This is a partial run until 12/12 machines finish. Source/target ROC use the official masks; pAUC uses max FPR 0.1. No 1-epoch results are mixed into this run.</div>'
    html_doc += '<p class="actions"><a href="losses.csv">Per-epoch loss CSV</a><a href="metrics.csv">Verified metrics CSV</a><a href="snapshot.json">Snapshot JSON</a><a href="performance.csv">GPU samples CSV</a></p>'
    html_doc += warning_html
    html_doc += '<h2>Machine progress</h2><div class="scroll"><table><tr><th>Split</th><th>Machine</th><th>Status</th><th>Epochs</th><th>Train / val loss</th><th>Notes</th></tr>'+ "".join(table)+'</table></div>'
    html_doc += '<p><a href="dataset/index.html">数据集统计：训练、验证和测试划分 / Dataset statistics</a> | <a href="acoustics/index.html">12类机器正常/异常声音信号图</a> | <a href="metrics-guide.html">source/target与指标说明</a></p>'
    html_doc += '<h2>Loss curves</h2><button onclick="document.getElementById(\'overview\').src=\'loss-overview.png\'">Include first epoch</button><button onclick="document.getElementById(\'overview\').src=\'loss-overview-detail.png\'">Detail from epoch 2</button><a href="loss-overview-detail.png"><img id="overview" src="loss-overview-detail.png"></a><div class="grid">'+ "".join(cards)+'</div>'
    html_doc += '<section id="official-metrics"><p><a href="metrics-official.html">Open official metrics in a separate page</a></p>' + (out/"metrics-official-fragment.html").read_text(encoding="utf-8") + '</section>'
    html_doc += '<h2>Score and ROC charts</h2>'+ "".join(result_images)
    html_doc += f'<h2>Refresh command</h2><pre>cd /home/wangji/acoustic-recognition\n{e(command)}</pre><p>This page refreshes every 60 seconds. Monitor writes new charts atomically and reads training files only.</p></main></body></html>'
    text(out/"index.html",html_doc)


def update(epochs, out, cache):
    run = WORK/f"epochs-{epochs}"
    jobs = active(epochs)
    machines = config()
    labels = eval_labels(BASELINE/"datasets/eval_data_list_2026.csv",[m for mode,m in machines if mode=="eval"])
    states, metrics, warnings = [], [], []
    for mode,machine in machines:
        history, issues = losses(run/"logs/baseline"/name(mode,machine)/"log.csv")
        marker = run/"machine-logs"/f"{mode}-{machine}.ok"
        status = "queued"
        if machine in jobs:
            status = "scoring" if jobs[machine]["scoring"] or len(history)>=epochs else "training"
        elif history:
            status = "inactive"
        if marker.is_file():
            key = ("metrics",mode,machine)
            try:
                signature = completion_signature(run,mode,machine)
                cached = cache.get(key)
                if cached is None or cached["signature"] != signature:
                    rows, charts = completed(run,mode,machine,epochs,labels,history)
                    for row,vals,lab in charts:
                        result_charts(out,row,vals,lab)
                    cache[key] = {"signature":signature,"rows":rows}
                metrics.extend(cache[key]["rows"])
                status = "complete"
            except Exception as exc:
                status = "validation_error"
                issues.append(str(exc))
        states.append({"mode":mode,"machine":machine,"epochs":len(history),"target_epochs":epochs,
            "status":status,"pid":jobs.get(machine,{}).get("pid"),"losses":history,"warnings":issues})
        warnings.extend(f"{mode}/{machine}: {issue}" for issue in issues)
    complete = sum(s["status"]=="complete" for s in states)
    flat = [{"mode":s["mode"],"machine":s["machine"],**row} for s in states for row in s["losses"]]
    csv_file(out/"losses.csv",flat,("mode","machine","epoch",*FIELDS))
    csv_file(out/"metrics.csv",metrics,("mode","machine","score","epochs","samples","validated",*METRICS))
    summaries = official_summaries(metrics)
    metric_exports(out,metrics,summaries)
    loss_charts(out,states,epochs,cache)
    metric_sig = tuple((r["mode"],r["machine"],r["score"],*(r[m] for m in METRICS)) for r in metrics)
    if cache.get("metric_chart") != metric_sig:
        metric_chart(out,metrics,summaries,epochs,complete)
        cache["metric_chart"] = metric_sig
    resources = telemetry(jobs)
    perf_path = out/"performance.csv"
    perf_fields = ("timestamp","gpu_name","gpu_utilization_pct","gpu_memory_used_mib","gpu_memory_total_mib","gpu_power_w","training_process_count","training_cpu_percent_since_start","training_rss_mib","gpu_error")
    perf = []
    if perf_path.is_file():
        with perf_path.open(newline="") as stream:
            perf = list(csv.DictReader(stream))[-10079:]
    perf.append(resources)
    csv_file(perf_path,perf,perf_fields)
    snapshot = {"updated":resources["timestamp"],"target_epochs":epochs,"completed_machines":complete,
        "total_machines":12,"partial":complete<12,"metrics_scope":"Completed validated machines only",
        "metric_definition":{"AUCsource":"source normal + all anomalies","AUCtarget":"target normal + all anomalies",
            "pAUC":"standardized partial AUC; max_fpr=0.1","P/R/F1":"training-derived baseline threshold"},
        "machines":states,"metrics":metrics,"official_score_summary":summaries,"resources":resources,"warnings":warnings}
    text(out/"snapshot.json",json.dumps(snapshot,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    dashboard(out,snapshot)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--interval",type=int,default=60)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.epochs<1 or args.interval<10:
        parser.error("positive epochs and interval >= 10 are required")
    out = (args.output or WORK/f"epochs-{args.epochs}/visualizations").resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/".monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            if not args.watch:
                print(f"Live monitor already refreshing {out}; existing watcher will publish the next snapshot.", flush=True)
                return
            raise SystemExit(f"Monitor is already writing {out}")
        cache = {}
        while True:
            start = time.monotonic()
            snapshot = update(args.epochs,out,cache)
            print(f'{snapshot["updated"]}: {snapshot["completed_machines"]}/12 complete, '
                  f'{len(snapshot["metrics"])} verified score sets; {out/"index.html"}',flush=True)
            if not args.watch or snapshot["completed_machines"] == 12:
                return
            time.sleep(max(1,args.interval-(time.monotonic()-start)))


if __name__=="__main__":
    main()

