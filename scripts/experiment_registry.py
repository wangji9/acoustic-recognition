"""Experiment registry and MATLAB-style AAAI model comparison & progression plots."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import matplotlib.pyplot as plt

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from matlab_style import (
    MATLAB_BLUE, MATLAB_ORANGE, MATLAB_GREEN, MATLAB_PURPLE,
    apply_matlab_style, save_matlab_fig
)

PROJECT = SCRIPTS_DIR.parent
EXP_DIR = PROJECT / "artifacts/experiments"
REGISTRY_PATH = EXP_DIR / "registry.json"
FIG_DIR = EXP_DIR / "figures"

apply_matlab_style()


def load_registry() -> list[dict]:
    if not REGISTRY_PATH.is_file():
        return []
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8")).get("experiments", [])
    except (OSError, json.JSONDecodeError):
        return []


def save_registry(experiments: list[dict]):
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps({"experiments": experiments}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_registry_figures(experiments)


def register_experiment(
    exp_id: str,
    model_name: str,
    model_family: str,
    dataset: str,
    epochs: int,
    run_dir: str,
    summary_json: dict,
    notes: str = "",
    score_mode: str = "best",
):
    experiments = load_registry()
    g = summary_json.get("global", {})

    def _pick(split: str):
        sp = g.get(split, {})
        if not sp:
            return {}
        if score_mode in sp:
            return {"score_mode": score_mode, **sp[score_mode]}
        best_k = max(sp.keys(), key=lambda k: sp[k].get("official_score", 0.0))
        return {"score_mode": best_k, **sp[best_k]}

    dev_m = _pick("dev")
    eval_m = _pick("eval")
    all_scores = [v.get("official_score", 0.0) for v in (dev_m, eval_m) if v]
    overall_official = float(np.mean(all_scores)) if all_scores else 0.0

    record = {
        "id": exp_id,
        "model_name": model_name,
        "model_family": model_family,
        "dataset": dataset,
        "epochs": epochs,
        "run_dir": run_dir,
        "notes": notes,
        "timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "overall_official_score": overall_official,
        "dev": dev_m,
        "eval": eval_m,
        "global": g,
    }
    experiments = [e for e in experiments if e.get("id") != exp_id]
    experiments.append(record)
    save_registry(experiments)
    return record


def plot_registry_figures(experiments: list[dict]):
    if not experiments:
        return []
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [f"{e['model_name']}\n(E{e['epochs']})" for e in experiments]
    dev_off = [e.get("dev", {}).get("official_score", 0.0) * 100 for e in experiments]
    eval_off = [e.get("eval", {}).get("official_score", 0.0) * 100 for e in experiments]
    dev_auc = [e.get("dev", {}).get("AUC", 0.0) * 100 for e in experiments]
    eval_auc = [e.get("eval", {}).get("AUC", 0.0) * 100 for e in experiments]
    overall = [e.get("overall_official_score", 0.0) * 100 for e in experiments]

    # 1. Grouped Bar Chart: Model Comparison
    x = np.arange(len(names))
    w = 0.18
    fig, ax = plt.subplots(figsize=(max(8.5, len(names) * 1.9), 4.5))
    b1 = ax.bar(x - 1.5 * w, dev_off, w, color=MATLAB_BLUE, edgecolor="#111111", linewidth=0.5, label="Dev Official Score")
    b2 = ax.bar(x - 0.5 * w, eval_off, w, color=MATLAB_ORANGE, edgecolor="#111111", linewidth=0.5, label="Eval Official Score")
    b3 = ax.bar(x + 0.5 * w, dev_auc, w, color=MATLAB_GREEN, edgecolor="#111111", linewidth=0.5, label="Dev AUC")
    b4 = ax.bar(x + 1.5 * w, eval_auc, w, color=MATLAB_PURPLE, edgecolor="#111111", linewidth=0.5, label="Eval AUC")
    for bars in (b1, b2, b3, b4):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score (%)")
    ax.set_title("Baseline vs SOTA Model Comparison on DCASE 2026 Task 2")
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    p1 = FIG_DIR / "model_comparison.png"
    save_matlab_fig(fig, p1)

    # 2. Historical Progression Line Plot
    fig2, ax2 = plt.subplots(figsize=(max(8.0, len(names) * 1.6), 4.0))
    ax2.plot(x, overall, marker="o", linewidth=2.0, markersize=7, color=MATLAB_BLUE, label="Mean Official Score")
    ax2.plot(x, dev_off, marker="s", linewidth=1.5, markersize=6, linestyle="--", color=MATLAB_GREEN, label="Dev Official Score")
    ax2.plot(x, eval_off, marker="^", linewidth=1.5, markersize=6, linestyle="-.", color=MATLAB_ORANGE, label="Eval Official Score")
    for xi, yi in zip(x, overall):
        ax2.annotate(f"{yi:.2f}%", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("Official Score (%)")
    ax2.set_title("AAAI Iterative Experiment Progression")
    ax2.legend(loc="lower right")
    fig2.tight_layout()
    p2 = FIG_DIR / "history_progression.png"
    save_matlab_fig(fig2, p2)
    return [p1.name, p2.name]


def main():
    # Seed registry with completed DCASE 2026 Official AE Baseline (epochs=100) if present
    base_dir = PROJECT / "artifacts/dcase-baseline/epochs-100"
    sum_path = base_dir / "summary.json"
    if sum_path.is_file():
        summary_json = json.loads(sum_path.read_text(encoding="utf-8"))
        register_experiment(
            exp_id="dcase2026-ae-baseline-e100",
            model_name="DCASE Official AE",
            model_family="Baseline (Dense Autoencoder)",
            dataset="DCASE2026-Task2",
            epochs=100,
            run_dir="epochs-100",
            summary_json=summary_json,
            notes="Official DCASE 2026 Task 2 Dense Autoencoder baseline (MSE & Selective Mahalanobis)",
        )
        print("Registered DCASE Official AE Baseline (epochs-100) in registry.json")


if __name__ == "__main__":
    main()
