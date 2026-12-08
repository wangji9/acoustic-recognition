"""Summarize matched trials and locate false alarms and misses by recording."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from diagnose_frequency_fusion import BASELINE
from lab_data import METRICS
from report_frequency_refinement import paired_change
from report_six_directions import machine_metrics, read_rows, save, trainings
from six_direction_study import SEEDS, completed


def export(report):
    methods = [BASELINE, "D5-final-cosine-15"]
    for filename in ("frozen-eval.json", "conditions-frozen-eval.json"):
        methods.extend(json.loads((report / filename).read_text())["methods"])
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    summary, machines, convergence, cases, domain_errors = [], [], [], [], []
    for split in ("dev", "eval"):
        results = completed(root / split)
        for name in methods:
            totals, grouped = [], defaultdict(list)
            for seed in SEEDS:
                path, scores = results[name][seed]
                totals.append(scores)
                context = dict(split=split, method=name, seed=seed, run=path.name)
                predictions = read_rows(path / "predictions.csv")
                machines.extend({**context, **row} for row in machine_metrics(predictions))
                convergence.extend({**context, **row} for row in trainings(path))
                normal = defaultdict(list)
                for row in read_rows(path / "validation_scores.csv"):
                    normal[row["machine"]].append(float(row["score"]))
                thresholds = {machine: np.quantile(values, 0.95) for machine, values in normal.items()}
                for row in predictions:
                    machine, domain, label = row["machine"], row["domain"], int(row["label"])
                    margin = float(row["score"]) - thresholds[machine]
                    wrong = int((margin > 0) != bool(label))
                    grouped[machine, domain, label].append(wrong)
                    if wrong:
                        cases.append({**context, **row, "normal_validation_p95": thresholds[machine],
                                      "error": "miss" if label else "false_alarm"})
            for (machine, domain, label), errors in grouped.items():
                domain_errors.append(dict(split=split, method=name, machine=machine, domain=domain, label=label,
                                          decisions=len(errors), error_fraction=mean(errors)))
            row = dict(split=split, method=name, runs=len(SEEDS))
            for metric in METRICS:
                scores = [100 * trial[metric] for trial in totals]
                row[f"{metric}_mean_pct"], row[f"{metric}_sd_pct"] = mean(scores), stdev(scores)
            summary.append(row)
    rng = np.random.default_rng(2026)
    pairs = [paired_change(machines, method, split, rng, BASELINE) for split in ("dev", "eval")
             for method in methods if method != BASELINE]
    for name, values in (("comparison", summary), ("metrics-per-machine-and-seed", machines),
                         ("paired-deltas", pairs), ("training-stopping", convergence),
                         ("domain-errors", domain_errors), ("bad-cases", cases)):
        save(report / (name + ".csv"), values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    export(parser.parse_args().report)
