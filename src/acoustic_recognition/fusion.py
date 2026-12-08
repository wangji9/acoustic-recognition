"""Fuse same-split predictions using only normal-validation calibration."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from .evaluation import metrics_for_section, summarize
from .experiment import write_csv
from .progress import Progress, write_json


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


def latest(root, name, seed):
    for path in sorted(root.glob(f"*_{name}_s{seed}"), reverse=True):
        info = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if info["status"] == "complete" and info["experiment"] == name:
            return path
    raise FileNotFoundError(f"No completed inputs for {name}, seed {seed}, under {root}")


def fuse(run, members, method, progress):
    tables = [read_predictions(path / "predictions.csv") for path in members]
    if any(table.keys() != tables[0].keys() for table in tables[1:]):
        raise ValueError("Fusion members scored different recordings")
    calibration = [validation_stats(path / "events.jsonl") for path in members]
    sections = sorted({key[:2] for key in tables[0]})
    predictions, metrics, parameters = [], [], []
    for index, (machine, section) in enumerate(sections, 1):
        normal = np.array([stats[machine, section] for stats in calibration])
        p95 = np.maximum(normal[:, 1], 1e-8)
        tail_ratio = np.clip((p95 - normal[:, 0]) / p95, 0.15, 0.8)
        weights = 1 / tail_ratio if method == "relative_spread" else np.ones(len(members))
        weights /= weights.sum()
        keys = [key for key in tables[0] if key[:2] == (machine, section)]
        raw = np.array([[float(table[key]["score"]) for key in keys] for table in tables])
        scores = weights @ (raw / p95[:, None])
        rows = [{**tables[0][key], "label": int(tables[0][key]["label"]), "score": float(score)}
                for key, score in zip(keys, scores, strict=True)]
        predictions.extend(rows)
        measured = metrics_for_section(rows, "dcase")
        metrics.append({"machine": machine, "section": section, "clips": len(rows), **measured})
        parameters.extend({"machine": machine, "section": section, "member": path.name,
                           "validation_mean": float(avg), "validation_p95": float(scale),
                           "weight": float(weight)}
                          for path, (avg, scale), weight in zip(members, normal, weights, strict=True))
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
    args = parser.parse_args()
    root = Path(os.getenv("ACOUSTIC_RUN_ROOT", "artifacts/research/runs")) / "dcase2026" / args.split
    members = [latest(root, name, args.seed) for name in args.members]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = root / f"{stamp}_{args.name}_s{args.seed}"
    run.mkdir()
    info = {"dataset": "dcase2026", "split": args.split, "experiment": args.name, "seed": args.seed,
            "model": "fusion", "method": args.method, "id": run.name, "pid": os.getpid(),
            "status": "running", "epochs": 0, "members": [member.name for member in members],
            "note": "Per-machine normal-validation calibration followed by clip-wise score fusion."}
    write_json(run / "config.json", info)
    write_json(run / "run.json", info)
    progress = Progress(run)
    progress.emit("started")
    print(f"Run: {run}", flush=True)
    try:
        fuse(run, members, args.method, progress)
    except (Exception, KeyboardInterrupt) as exc:
        progress.emit("failed", error=str(exc))
        write_json(run / "run.json", {**info, "status": "failed", "error": str(exc)})
        raise
    progress.emit("complete")
    write_json(run / "run.json", {**info, "status": "complete"})


if __name__ == "__main__":
    main()
