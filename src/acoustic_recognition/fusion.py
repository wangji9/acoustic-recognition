"""Fuse same-split predictions using only normal-validation calibration."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from .evaluation import metrics_for_section, summarize
from .experiment import write_csv
from .progress import Progress, write_json
from .score_calibration import calibrate


def read_predictions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["machine"], row["section"], row["file"]): row for row in csv.DictReader(stream)}


def validation_stats(path):
    values = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["phase"] == "validation_scores":
                values[row["machine"], row["section"]] = (row["normal_score_mean"], row["normal_score_p95"])
    return values


def validation_scores(path):
    scores = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scores[row["machine"], row["section"]].append(float(row["score"]))
    return {section: np.asarray(values) for section, values in scores.items()}


def latest(root, name, seed, require_validation=False):
    for path in sorted(root.glob(f"*_{name}_s{seed}"), reverse=True):
        info = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if (info["status"] == "complete" and info["experiment"] == name
                and (not require_validation or (path / "validation_scores.csv").is_file())):
            return path
    raise FileNotFoundError(f"No completed inputs for {name}, seed {seed}, under {root}")


def fuse(run, members, method, progress, normalization="p95", fixed_weights=None):
    tables = [read_predictions(path / "predictions.csv") for path in members]
    if any(table.keys() != tables[0].keys() for table in tables[1:]):
        raise ValueError("Fusion members scored different recordings")
    calibration = [validation_stats(path / "events.jsonl") for path in members]
    references = [validation_scores(path / "validation_scores.csv") for path in members] if normalization != "p95" else []
    sections = sorted({key[:2] for key in tables[0]})
    predictions, metrics, parameters = [], [], []
    for index, (machine, section) in enumerate(sections, 1):
        normal = np.array([stats[machine, section] for stats in calibration])
        p95 = np.maximum(normal[:, 1], 1e-8)
        tail_ratio = np.clip((p95 - normal[:, 0]) / p95, 0.15, 0.8)
        weights = (np.asarray(fixed_weights, dtype=float) if fixed_weights else
                   1 / tail_ratio if method == "relative_spread" else np.ones(len(members)))
        weights /= weights.sum()
        keys = [key for key in tables[0] if key[:2] == (machine, section)]
        raw = np.array([[float(table[key]["score"]) for key in keys] for table in tables])
        if normalization == "p95":
            normalized = raw / p95[:, None]
            scales = list(zip(np.zeros(len(p95)), p95, strict=True))
        else:
            calibrated = [calibrate(branch, bank[machine, section], normalization)
                          for branch, bank in zip(raw, references, strict=True)]
            normalized = np.stack([values for values, _, _ in calibrated])
            scales = [(center, scale) for _, center, scale in calibrated]
        scores = weights @ normalized
        rows = [{**tables[0][key], "label": int(tables[0][key]["label"]), "score": float(score)}
                for key, score in zip(keys, scores, strict=True)]
        predictions.extend(rows)
        measured = metrics_for_section(rows, "dcase")
        metrics.append({"machine": machine, "section": section, "clips": len(rows), **measured})
        parameters.extend({"machine": machine, "section": section, "member": path.name,
                           "validation_mean": float(avg), "validation_p95": float(quantile),
                           "normalization": normalization, "center": float(center), "scale": float(scale),
                           "weight": float(weight)}
                          for path, (avg, quantile), (center, scale), weight
                          in zip(members, normal, scales, weights, strict=True))
        progress.emit("evaluate", machine=machine, section=section, current=index,
                      total=len(sections), unit="section", **measured)
    write_csv(run / "predictions.csv", predictions)
    write_csv(run / "metrics.csv", metrics)
    write_csv(run / "calibration.csv", parameters)
    write_json(run / "summary.json", {"sections": len(sections), "test_clips": len(predictions),
                                      **summarize(metrics)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("members", nargs="+")
    parser.add_argument("--split", required=True, choices=("dev", "eval"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--method", choices=("equal", "relative_spread"), default="equal")
    parser.add_argument("--normalization", choices=("p95", "zscore", "iqr", "quantile"), default="p95")
    parser.add_argument("--weights", nargs="+", type=float)
    args = parser.parse_args()
    if args.weights and (len(args.weights) != len(args.members) or not all(weight > 0 for weight in args.weights)):
        parser.error("Provide one positive weight per member")
    root = Path(os.getenv("ACOUSTIC_RUN_ROOT", "artifacts/research/runs")) / "dcase2026" / args.split
    members = [latest(root, name, args.seed, require_validation=args.normalization != "p95") for name in args.members]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = root / f"{stamp}_{args.name}_s{args.seed}"
    run.mkdir()
    info = {"dataset": "dcase2026", "split": args.split, "experiment": args.name, "seed": args.seed,
            "model": "fusion", "method": args.method, "normalization": args.normalization,
            "weights": args.weights, "id": run.name, "pid": os.getpid(),
            "status": "running", "epochs": 0, "members": [member.name for member in members],
            "note": "Per-machine normal-validation calibration followed by clip-wise score fusion."}
    write_json(run / "config.json", info)
    write_json(run / "run.json", info)
    progress = Progress(run)
    progress.emit("started")
    print(f"Run: {run}", flush=True)
    try:
        fuse(run, members, args.method, progress, args.normalization, args.weights)
    except (Exception, KeyboardInterrupt) as exc:
        progress.emit("failed", error=str(exc))
        write_json(run / "run.json", {**info, "status": "failed", "error": str(exc)})
        raise
    progress.emit("complete")
    write_json(run / "run.json", {**info, "status": "complete"})


if __name__ == "__main__":
    main()
