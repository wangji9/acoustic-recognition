"""Archive frequency refinement scores, convergence, and paired benchmark comparisons."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import numpy as np

from diagnose_frequency_fusion import BASELINE
from acoustic_recognition.fusion import read_predictions
from lab_data import METRICS
from report_six_directions import machine_metrics, read_rows, save, trainings
from six_direction_study import SEEDS, completed


def paired_change(rows, method, split, rng, reference=BASELINE):
    def measurements(name):
        return {(r["seed"], r["machine"]): [r[k] for k in ("auc_source", "auc_target", "pauc")]
                for r in rows if r["split"] == split and r["method"] == name}

    base, improved = measurements(reference), measurements(method)
    machines = sorted({machine for _, machine in base})
    first, second = [np.array([[model[seed, machine] for machine in machines] for seed in SEEDS])
                     for model in (base, improved)]

    def aggregate(values):
        return (1 / np.mean(1 / values, axis=(-2, -1))).mean(axis=-1)

    n, m = len(SEEDS), len(machines)
    seeds = rng.integers(n, size=(4000, n, 1))
    indices = rng.integers(m, size=(4000, 1, m))
    samples = 100 * (aggregate(second[seeds, indices]) - aggregate(first[seeds, indices]))
    low, high = np.quantile(samples, (0.025, 0.975))
    return {"split": split, "method": method, "reference": reference, "machines": m,
            "delta_omega_pp": 100 * float(aggregate(second) - aggregate(first)),
            "paired_bootstrap_95_low_pp": float(low), "paired_bootstrap_95_high_pp": float(high)}


def ranking_errors(path):
    scopes = defaultdict(list)
    for key, row in read_predictions(path / "predictions.csv").items():
        scopes[key[:2]].append((key, row))
    records = {}
    for rows in scopes.values():
        scores = np.array([float(row["score"]) for _, row in rows])
        positive = np.array([row["label"] == "1" for _, row in rows])
        target_normal = np.array([row["domain"] == "target" for _, row in rows]) & ~positive
        for index, (key, row) in enumerate(rows):
            errors = scores[target_normal] - scores[index] if positive[index] else scores[index] - scores[positive]
            records[key] = (row["domain"], row["label"], float(np.mean(errors > 0) + 0.5 * np.mean(errors == 0)))
    return records


def case_recovery(trials, names, split):
    baseline = [ranking_errors(trials[BASELINE][seed][0]) for seed in SEEDS]
    for name in names:
        candidate = [ranking_errors(trials[name][seed][0]) for seed in SEEDS]
        for key, (domain, label, _) in baseline[0].items():
            old = mean(trial[key][2] for trial in baseline)
            new = mean(trial[key][2] for trial in candidate)
            yield {"split": split, "method": name, "machine": key[0], "section": key[1], "file": key[2],
                   "domain": domain, "label": label, "baseline_wrong_order_fraction": old,
                   "revised_wrong_order_fraction": new, "wrong_order_reduction": old - new}


def export(report, followup=False):
    plan = json.loads((report / "frozen-eval.json").read_text())
    if followup:
        extra = json.loads((report / "followup-frozen-eval.json").read_text())
        for family, models in extra["models"].items():
            plan["models"][family].extend(models)
        for key in ("dev_fusions", "eval_fusions"):
            plan[key].extend(extra[key])
    base = [*plan["reference_methods"], *(method for group in plan["models"].values() for method in group)]
    methods = {split: base + [entry["name"] for entry in plan[f"{split}_fusions"]] for split in ("dev", "eval")}
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    summaries, per_machine, convergence, paths = [], [], [], []
    frozen_names = [entry["name"] for entry in plan["eval_fusions"]]
    for split, names in methods.items():
        trials = completed(root / split)
        recovery = sorted(case_recovery(trials, frozen_names, split), key=lambda row: -row["wrong_order_reduction"])
        save(report / f"{split}-case-recovery.csv", recovery)
        for name in names:
            metrics = []
            for seed in SEEDS:
                path, saved = trials[name][seed]
                paths.append(path)
                metrics.append(saved)
                run = {"split": split, "method": name, "seed": seed, "run": path.name}
                per_machine.extend({**run, **row} for row in machine_metrics(read_rows(path / "predictions.csv")))
                convergence.extend({**run, **row} for row in trainings(path))
            result = {"split": split, "method": name, "runs": len(metrics)}
            for metric in METRICS:
                scores = [100 * row[metric] for row in metrics]
                result[f"{metric}_mean_pct"] = mean(scores)
                result[f"{metric}_sd_pct"] = stdev(scores)
            summaries.append(result)
    rng = np.random.default_rng(2026)
    pairs = [paired_change(per_machine, name, split, rng) for split, names in methods.items()
             for name in names if name != BASELINE]
    save(report / "comparison.csv", summaries)
    save(report / "metrics-per-machine-and-seed.csv", per_machine)
    save(report / "training-stopping.csv", convergence)
    save(report / "paired-deltas.csv", pairs)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    paths = export(args.report, args.followup)
    audit = Path(__file__).with_name("audit_dcase_outputs.py")
    subprocess.run([sys.executable, str(audit), "--data", os.environ["ACOUSTIC_DATA_ROOT"],
                    "--features", os.environ["ACOUSTIC_FEATURE_CACHE"],
                    "--output", str(args.report / "input-output-audit.csv"), *map(str, paths)], check=True)


if __name__ == "__main__":
    main()
