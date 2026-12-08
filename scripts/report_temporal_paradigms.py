"""Export the locked temporal study and audit its input and output alignment."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from lab_data import METRICS
from report_six_directions import machine_metrics, read_rows, save, trainings
from temporal_paradigm_study import BASE, SEEDS, completed


def export(report):
    grid = json.loads((report / "dev-fusion-grid.json").read_text())
    selected = json.loads((report / "eval-selections.json").read_text())
    eval_models = [method for group in selected["groups"] for method in group]
    methods = {
        "dev": list(dict.fromkeys([*BASE, *eval_models, *(item["name"] for item in grid)])),
        "eval": [*eval_models, *(item["name"] for item in selected["fusion"])],
    }
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    summaries, per_machine, convergence, paths = [], [], [], []
    for split, names in methods.items():
        result = completed(root / split)
        for method in names:
            runs = []
            for seed in SEEDS:
                path, metrics = result[method][seed]
                paths.append(path)
                runs.append(metrics)
                identity = {"split": split, "method": method, "seed": seed, "run": path.name}
                per_machine.extend({**identity, **row} for row in machine_metrics(read_rows(path / "predictions.csv")))
                convergence.extend({**identity, **row} for row in trainings(path))
            row = {"split": split, "method": method, "runs": len(runs)}
            for metric in METRICS:
                values = [100 * run[metric] for run in runs]
                row[f"{metric}_mean_pct"] = mean(values)
                row[f"{metric}_sd_pct"] = stdev(values)
            summaries.append(row)
    save(report / "comparison.csv", summaries)
    save(report / "metrics-per-machine-and-seed.csv", per_machine)
    save(report / "training-stopping.csv", convergence)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    paths = export(args.report)
    audit = Path(__file__).with_name("audit_dcase_outputs.py")
    subprocess.run([sys.executable, str(audit), "--data", os.environ["ACOUSTIC_DATA_ROOT"],
                    "--features", os.environ["ACOUSTIC_FEATURE_CACHE"],
                    "--output", str(args.report / "input-output-audit.csv"), *map(str, paths)], check=True)


if __name__ == "__main__":
    main()
