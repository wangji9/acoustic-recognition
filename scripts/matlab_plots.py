"""Generate MATLAB-style 300-DPI training loss, ROC, AUC, and score distribution figures for any run."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from matlab_style import (
    MATLAB_BLUE, MATLAB_ORANGE, MATLAB_GREEN, MATLAB_PURPLE,
    apply_matlab_style, save_matlab_fig
)
import visualize_dcase_training as vdt
import summarize_dcase_baseline as sdb

apply_matlab_style()


def _load_eval_labels():
    cfg_path = sdb.BASELINE / "datasets/machine_type_2026_eval.yaml"
    import yaml
    machines = set(yaml.safe_load(cfg_path.read_text())["DCASE2026T2"]["machine_type"].keys())
    return sdb.eval_labels(sdb.BASELINE / "datasets/eval_data_list_2026.csv", machines)


def generate_run_matlab_figures(run_dir: Path, epochs: int, model_label: str = "DCASE2026-AE"):
    out_dir = run_dir / "matlab_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    machines = vdt.config()
    # 1. 4x3 Loss Overview
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 10.5))
    axes = axes.ravel()
    has_any_loss = False
    for idx, (mode, machine) in enumerate(machines):
        ax = axes[idx]
        name = vdt.name(mode, machine)
        log_csv = run_dir / "logs/baseline" / name / "log.csv"
        rows, _ = vdt.losses(log_csv)
        if rows:
            has_any_loss = True
            ep = [r["epoch"] for r in rows]
            ax.plot(ep, [r["loss"] for r in rows], color=MATLAB_BLUE, linewidth=1.35, label="Train")
            ax.plot(ep, [r["val_loss"] for r in rows], color=MATLAB_ORANGE, linewidth=1.2, linestyle="--", label="Val")
            if len(ep) > 3:
                vals = [r["loss"] for r in rows[1:]] + [r["val_loss"] for r in rows[1:]]
                lo, hi = min(vals), max(vals)
                pad = (hi - lo) * 0.12 if hi > lo else 0.05
                ax.set_ylim(max(0.0, lo - pad), hi + pad)
        ax.set_title(f"({chr(97 + idx)}) {mode}/{machine}")
        if idx >= 9:
            ax.set_xlabel("Epoch")
        if idx % 3 == 0:
            ax.set_ylabel("Loss")
        if idx == 0 and rows:
            ax.legend(loc="upper right", fontsize=8)
    if has_any_loss:
        fig.suptitle(f"{model_label} | Training & Validation Loss Dynamics ({epochs} Epochs)", fontsize=13, fontweight="bold", y=0.995)
        fig.tight_layout()
        p = out_dir / "loss_overview.png"
        save_matlab_fig(fig, p)
        generated.append(p.name)
    else:
        plt.close(fig)

    # 2. Per-machine AUC / pAUC comparison from summary.json or snapshot.json
    snap_path = run_dir / "visualizations/snapshot.json"
    metrics_rows = []
    if snap_path.is_file():
        metrics_rows = json.loads(snap_path.read_text(encoding="utf-8")).get("metrics", [])
    elif (run_dir / "metrics_records.json").is_file():
        metrics_rows = json.loads((run_dir / "metrics_records.json").read_text(encoding="utf-8"))

    if metrics_rows:
        scores_avail = sorted({r["score"] for r in metrics_rows})
        primary_score = "MAHALA" if "MAHALA" in scores_avail else scores_avail[0]
        for sc in scores_avail:
            sub = [r for r in metrics_rows if r["score"] == sc]
            if not sub:
                continue
            labels = [f"{r['mode']}/{r['machine']}" for r in sub]
            x = np.arange(len(labels))
            w = 0.21
            fig, ax = plt.subplots(figsize=(12.5, 4.4))
            ax.bar(x - 1.5 * w, [r["AUC"] * 100 for r in sub], w, color=MATLAB_BLUE, edgecolor="#111111", linewidth=0.5, label="AUC")
            ax.bar(x - 0.5 * w, [r["AUCsource"] * 100 for r in sub], w, color=MATLAB_GREEN, edgecolor="#111111", linewidth=0.5, label="AUC (Source)")
            ax.bar(x + 0.5 * w, [r["AUCtarget"] * 100 for r in sub], w, color=MATLAB_ORANGE, edgecolor="#111111", linewidth=0.5, label="AUC (Target)")
            ax.bar(x + 1.5 * w, [r["pAUC"] * 100 for r in sub], w, color=MATLAB_PURPLE, edgecolor="#111111", linewidth=0.5, label="pAUC (FPR<=0.1)")
            ax.axhline(50.0, color="#64748b", linestyle=":", linewidth=0.9)
            ax.set_ylim(0, 105)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=28, ha="right")
            ax.set_ylabel("Score (%)")
            ax.set_title(f"{model_label} | Per-Machine Evaluation Metrics ({sc} Scoring)")
            ax.legend(loc="upper right", ncol=4)
            fig.tight_layout()
            p = out_dir / f"results_auc_{sc}.png"
            save_matlab_fig(fig, p)
            generated.append(p.name)

        # 3. ROC curves & Score Distributions for primary_score
        eval_lab = _load_eval_labels()
        fig_roc, axes_roc = plt.subplots(3, 4, figsize=(13.5, 9.2))
        axes_roc = axes_roc.ravel()
        fig_dist, axes_dist = plt.subplots(3, 4, figsize=(13.5, 9.2))
        axes_dist = axes_dist.ravel()
        plotted_scores = False

        for idx, (mode, machine) in enumerate(machines):
            score_dir = run_dir / "results" / f"{mode}_data" / f"baseline_{primary_score}"
            csvs = list(score_dir.glob(f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"))
            if not csvs:
                continue
            plotted_scores = True
            with csvs[0].open(newline="") as fh:
                rows = list(csv.reader(fh))
            scores_map = {r[0]: float(r[1]) for r in rows}
            if mode == "dev":
                lab = {k: sdb.filename_label(k) for k in scores_map}
            else:
                lab = eval_lab[machine]

            y_true = np.array([lab[k][1] for k in scores_map])
            y_score = np.array([scores_map[k] for k in scores_map])
            domains = np.array([lab[k][0] for k in scores_map])

            ax_r = axes_roc[idx]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc_val = roc_auc_score(y_true, y_score) * 100
            ax_r.plot(fpr, tpr, color=MATLAB_BLUE, linewidth=1.6, label=f"All ({auc_val:.1f}%)")
            for dom, col, lbl in (("source", MATLAB_GREEN, "Src"), ("target", MATLAB_ORANGE, "Tgt")):
                mask = (domains == dom) | (y_true == 1)
                if len(np.unique(y_true[mask])) == 2:
                    f_d, t_d, _ = roc_curve(y_true[mask], y_score[mask])
                    a_d = roc_auc_score(y_true[mask], y_score[mask]) * 100
                    ax_r.plot(f_d, t_d, color=col, linewidth=1.1, linestyle="--", label=f"{lbl} ({a_d:.1f}%)")
            ax_r.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=0.8)
            ax_r.set_xlim(0, 1)
            ax_r.set_ylim(0, 1.02)
            ax_r.set_title(f"({chr(97 + idx)}) {mode}/{machine}")
            ax_r.legend(loc="lower right", fontsize=7.5)
            if idx >= 8:
                ax_r.set_xlabel("FPR")
            if idx % 4 == 0:
                ax_r.set_ylabel("TPR")

            ax_d = axes_dist[idx]
            norm_s = y_score[y_true == 0]
            anom_s = y_score[y_true == 1]
            bins = np.linspace(min(y_score), max(y_score), 24) if max(y_score) > min(y_score) else 10
            ax_d.hist(norm_s, bins=bins, alpha=0.65, color=MATLAB_BLUE, edgecolor="#111111", linewidth=0.4, label="Normal")
            ax_d.hist(anom_s, bins=bins, alpha=0.65, color=MATLAB_ORANGE, edgecolor="#111111", linewidth=0.4, label="Anomalous")
            ax_d.set_title(f"({chr(97 + idx)}) {mode}/{machine}")
            if idx == 0:
                ax_d.legend(loc="upper right", fontsize=7.5)
            if idx >= 8:
                ax_d.set_xlabel("Anomaly Score")
            if idx % 4 == 0:
                ax_d.set_ylabel("Count")

        if plotted_scores:
            fig_roc.suptitle(f"{model_label} | ROC Curves Across 12 Machines ({primary_score})", fontsize=13, fontweight="bold", y=0.995)
            fig_roc.tight_layout()
            p_roc = out_dir / f"results_roc_{primary_score}.png"
            save_matlab_fig(fig_roc, p_roc)
            generated.append(p_roc.name)

            fig_dist.suptitle(f"{model_label} | Normal vs Anomalous Score Distributions ({primary_score})", fontsize=13, fontweight="bold", y=0.995)
            fig_dist.tight_layout()
            p_dist = out_dir / f"results_score_dist_{primary_score}.png"
            save_matlab_fig(fig_dist, p_dist)
            generated.append(p_dist.name)
        else:
            plt.close(fig_roc)
            plt.close(fig_dist)

    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--label", default="DCASE2026-AE")
    args = parser.parse_args()
    figs = generate_run_matlab_figures(args.run_dir.resolve(), args.epochs, args.label)
    print(f"Generated {len(figs)} MATLAB figures in {args.run_dir / 'matlab_figures'}: {figs}")


if __name__ == "__main__":
    main()
