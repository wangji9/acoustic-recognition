"""Locate ranking errors and threshold crossings in the NA-BEATs frequency fusion."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from acoustic_recognition.fusion import latest, read_predictions
from acoustic_recognition.score_calibration import calibrate
from audit_dcase_outputs import read_rows
from report_six_directions import save
from six_direction_study import SEEDS


BASELINE = "NA-BEATs-DomainContrastive-FrequencyKNN"


def references(path):
    return {(r["machine"], r["section"], r["file"]): float(r["score"]) for r in read_rows(path)}


def diagnostics(root, seed):
    baseline = latest(root, BASELINE, seed)
    config = json.loads((baseline / "config.json").read_text())
    paths = [root / member for member in config["members"]]
    scopes = defaultdict(list)
    fused = read_predictions(baseline / "predictions.csv")
    for key in fused:
        scopes[key[:2]].append(key)
    tables = [read_predictions(path / "predictions.csv") for path in paths]
    references_by_key = [references(path / "validation_scores.csv") for path in paths]
    weights = np.array(config["weights"]) / sum(config["weights"])
    for (machine, section), keys in scopes.items():
        normal_keys = sorted(k for k in references_by_key[0] if k[:2] == (machine, section))
        normal = np.array([[v[k] for k in normal_keys] for v in references_by_key])
        raw = np.array([[float(table[k]["score"]) for k in keys] for table in tables])
        values = np.stack([calibrate(x, v, "iqr")[0] for x, v in zip(raw, normal, strict=True)])
        null = np.stack([calibrate(v, v, "iqr")[0] for v in normal])
        scores = np.vstack([values, weights @ values])
        thresholds = np.quantile(np.vstack([null, weights @ null]), 0.95, axis=1)
        alert = scores > thresholds[:, None]
        anomalous = np.array([int(fused[k]["label"]) == 1 for k in keys])
        normal_domains = np.array([fused[k]["domain"] for k in keys])
        for column, key in enumerate(keys):
            score = scores[:, column]
            pos = anomalous[column]
            if pos:
                rank_error = [(scores[:, ~anomalous & (normal_domains == domain)] >= score[:, None]).mean(axis=1)
                              for domain in ("source", "target")]
            else:
                err = (scores[:, anomalous] <= score[:, None]).mean(axis=1)
                rank_error = [err if normal_domains[column] == domain else np.zeros(len(score))
                              for domain in ("source", "target")]
            row = {"split": root.name, "seed": seed, "machine": machine, "section": section,
                   "file": key[2], "domain": normal_domains[column], "label": int(pos)}
            for j, branch in enumerate(("d5", "e6", "fusion")):
                row[f"{branch}_calibrated_score"] = float(score[j])
                row[f"{branch}_margin_p95"] = float(score[j] - thresholds[j])
                row[f"{branch}_error_p95"] = int(alert[j, column] != pos)
                for domain, errors in zip(("source", "target"), rank_error, strict=True):
                    row[f"{branch}_{domain}_ranking_error"] = float(errors[j])
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("dev", "eval"), default="dev")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026" / args.split
    records = [r for seed in SEEDS for r in diagnostics(root, seed)]
    grouped, clips = defaultdict(list), defaultdict(list)
    for r in records:
        grouped[r["machine"], r["domain"], r["label"]].append(r)
        clips[r["machine"], r["file"]].append(r)
    breakdown = []
    for (machine, domain, label), rows in sorted(grouped.items()):
        values = {"machine": machine, "domain": domain, "label": label, "clips": len(rows) // len(SEEDS)}
        for branch in ("d5", "e6", "fusion"):
            values[f"{branch}_error_rate_p95"] = float(np.mean([r[f"{branch}_error_p95"] for r in rows]))
            for group in ("source", "target"):
                values[f"{branch}_{group}_ranking_error"] = float(np.mean([
                    r[f"{branch}_{group}_ranking_error"] for r in rows]))
        breakdown.append(values)
    cases = []
    for rows in clips.values():
        item = {k: rows[0][k] for k in ("split", "machine", "section", "file", "domain", "label")}
        for k in (key for key in rows[0] if key not in item and key != "seed"):
            item[k] = float(np.mean([r[k] for r in rows]))
        item["target_rank_error_delta"] = item["fusion_target_ranking_error"] - item["d5_target_ranking_error"]
        cases.append(item)
    save(args.output / f"{args.split}-all-clip-diagnostics.csv", records)
    save(args.output / f"{args.split}-domain-errors.csv", breakdown)
    save(args.output / f"{args.split}-bad-cases.csv", sorted(cases, key=lambda r: -r["target_rank_error_delta"]))
    print(f"{args.split}: analyzed {len(cases)} clips across {len(SEEDS)} seeds.")


if __name__ == "__main__":
    main()
