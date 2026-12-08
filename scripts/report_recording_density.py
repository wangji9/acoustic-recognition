"""Summarize matched trials and locate false alarms and misses by recording."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from diagnose_frequency_fusion import BASELINE
from acoustic_recognition.fusion import validation_scores
from lab_data import METRICS
from report_frequency_refinement import paired_change
from report_six_directions import machine_metrics, read_rows, save, trainings
from six_direction_study import SEEDS, completed


def normal_thresholds(path):
    saved = path / "validation_scores.csv"
    if saved.is_file():
        normal = validation_scores(saved)
        return {key: np.quantile(list(values.values()), 0.95) for key, values in normal.items()}
    # The matched fusions in this study use fixed weights and IQR calibration.
    config = json.loads((path / "config.json").read_text())
    members = {name: validation_scores(path.parent / name / "validation_scores.csv") for name in config["members"]}
    normal = defaultdict(dict)
    for row in read_rows(path / "calibration.csv"):
        key = row["machine"], row["section"]
        for file, score in members[row["member"]][key].items():
            calibrated = (score - float(row["center"])) / float(row["scale"])
            normal[key][file] = normal[key].get(file, 0.0) + float(row["weight"]) * calibrated
    return {key: np.quantile(list(values.values()), 0.95) for key, values in normal.items()}


def export(report):
    methods = [BASELINE, "D5-final-cosine-15"]
    for filename in ("frozen-eval.json", "conditions-frozen-eval.json"):
        methods.extend(json.loads((report / filename).read_text())["methods"])
    for stage in ("encoder", "transfer", "support"):
        plan = report / (stage + "-frozen-eval.json")
        if plan.is_file():
            methods.extend(json.loads(plan.read_text())["methods"])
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
                thresholds = normal_thresholds(path)
                for row in predictions:
                    machine, domain, label = row["machine"], row["domain"], int(row["label"])
                    threshold = thresholds[machine, row["section"]]
                    margin = float(row["score"]) - threshold
                    wrong = int((margin > 0) != bool(label))
                    grouped[machine, domain, label].append(wrong)
                    if wrong:
                        cases.append({**context, **row, "normal_validation_p95": threshold,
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
    for label in ("Attributes", "OneShotConditions"):
        observed = f"NA-BEATs-DomainContrastive-{label}-observed"
        if observed in methods:
            for split in ("dev", "eval"):
                for control in ("D5-final-cosine-15", observed.replace("observed", "shuffled")):
                    pairs.append(paired_change(machines, observed, split, rng, control))
    for name, values in (("comparison", summary), ("metrics-per-machine-and-seed", machines),
                         ("paired-deltas", pairs), ("training-stopping", convergence),
                         ("domain-errors", domain_errors), ("bad-cases", cases)):
        save(report / (name + ".csv"), values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    export(parser.parse_args().report)
