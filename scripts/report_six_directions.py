"""Export the numbered DCASE comparison and per-machine metrics from saved scores."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

from audit_dcase_outputs import read_rows
from six_direction_study import SEEDS, completed


METRICS = ("auc", "auc_source", "auc_target", "pauc", "omega")


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def machine_metrics(predictions):
    for machine in sorted({row["machine"] for row in predictions}):
        values = [row for row in predictions if row["machine"] == machine]
        y = np.array([int(row["label"]) for row in values])
        s = np.array([float(row["score"]) for row in values])
        domains = np.array([row["domain"] for row in values])
        domain_aucs = []
        for domain in ("source", "target"):
            keep = (domains == domain) | (y != 0)
            domain_aucs.append(roc_auc_score(y[keep], s[keep]))
        auc = roc_auc_score(y, s)
        pauc = roc_auc_score(y, s, max_fpr=0.1)
        yield {"machine": machine, "auc": auc, "auc_source": domain_aucs[0], "auc_target": domain_aucs[1],
               "pauc": pauc, "omega": float(hmean([*domain_aucs, pauc]))}


def official_metrics(path, split):
    for row in read_rows(path):
        if row["mode"] == split and row["score"] == "MSE":
            source, target, pauc = (float(row[key]) for key in ("AUCsource", "AUCtarget", "pAUC"))
            yield {"machine": row["machine"], "auc": float(row["AUC"]), "auc_source": source, "auc_target": target,
                   "pauc": pauc, "omega": float(hmean([source, target, pauc]))}


def trainings(path):
    files = path / "history.csv"
    if not files.is_file():
        return []
    machines = list(read_rows(path / "metrics.csv"))
    history = read_rows(files)
    values = []
    for row in machines:
        curve = [float(item["validation_loss"]) for item in history if item["machine"] == row["machine"]]
        if curve:
            reference = min(curve[:-10]) if len(curve) > 10 else curve[0]
            tail = (reference - min(curve[-10:])) / max(reference, 1e-8)
            values.append({"machine": row["machine"], "trained_epochs": row["trained_epochs"],
                           "selected_epoch": row["selected_epoch"], "stop_reason": row["stop_reason"],
                           "best_validation_loss": min(curve), "last_ten_relative_improvement": tail})
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--official", type=Path, required=True)
    args = parser.parse_args()
    numbered = json.loads((args.report / "selected-numbered.json").read_text())
    directions = json.loads((args.report / "direction-winners.json").read_text())
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    summary, per_machine, convergence = [], [], []
    for split in ("dev", "eval"):
        all_runs = completed(root / split)
        labels = {**numbered, **directions}
        for label, method in labels.items():
            is_official = label == "E0"
            seeds = (13711,) if is_official else SEEDS
            trial_summary = []
            for seed in seeds:
                if is_official:
                    machines = list(official_metrics(args.official, split))
                    run_id = args.official.parent.parent.name
                else:
                    run, saved = all_runs[method][seed]
                    machines = list(machine_metrics(read_rows(run / "predictions.csv")))
                    run_id = run.name
                    convergence.extend({"split": split, "id": label, "method": method, "seed": seed, **row}
                                       for row in trainings(run))
                estimates = {key: float(hmean([row[key] for row in machines])) for key in METRICS}
                if not is_official:
                    assert abs(estimates["omega"] - saved["omega"]) < 1e-10, run_id
                trial_summary.append(estimates)
                per_machine.extend({"split": split, "id": label, "method": method, "seed": seed, "run": run_id,
                                    **row} for row in machines)
            estimates = {}
            for key in METRICS:
                values = [entry[key] * 100 for entry in trial_summary]
                estimates[f"{key}_mean_pct"] = mean(values)
                estimates[f"{key}_sd_pct"] = stdev(values) if len(values) > 1 else None
            summary.append({"split": split, "id": label, "method": method, "runs": len(seeds), **estimates})
    save(args.report / "numbered-and-direction-metrics.csv", summary)
    save(args.report / "metrics-per-machine-and-seed.csv", per_machine)
    if convergence:
        save(args.report / "selected-training-convergence.csv", convergence)
    print(f"Saved {len(summary)} split/method summaries and {len(per_machine)} machine/seed rows.")


if __name__ == "__main__":
    main()
