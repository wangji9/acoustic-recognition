"""Fuse same-split predictions using only normal-validation calibration."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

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
    scores = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scores[row["machine"], row["section"]][row["file"]] = float(row["score"])
    return scores


def latest(root, name, seed, require_validation=False):
    for path in sorted(root.glob(f"*_{name}_s{seed}"), reverse=True):
        info = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if (info["status"] == "complete" and info["experiment"] == name
                and (not require_validation or (path / "validation_scores.csv").is_file())):
            return path
    raise FileNotFoundError(f"No completed inputs for {name}, seed {seed}, under {root}")


def routed_scores(validation, test, weights, budget, policy, seed):
    """Replay a two-stage frequency/physical detector using archived independent branches."""
    cheap=weights[:-1]/weights[:-1].sum()
    def context(branches):
        coarse=cheap @ branches[:-1]
        disagreement=np.abs(branches[0]-branches[1])
        return coarse,np.stack((np.abs(coarse),disagreement,disagreement**2),axis=1)
    baseline,x=context(validation)
    score,xt=context(test)
    if policy in ("route_adaptive","route_matched"):
        target=np.log1p(np.abs(validation[-1]-baseline))
        router=Ridge(alpha=4).fit(x,target)
        trigger=np.quantile(router.predict(x),1-budget)
        val_mask=router.predict(x)>trigger
        test_mask=router.predict(xt)>trigger
    if policy!="route_adaptive":
        rng=np.random.default_rng(seed)
        val_budget=int(val_mask.sum()) if policy=="route_matched" else round(budget*len(baseline))
        test_budget=int(test_mask.sum()) if policy=="route_matched" else round(budget*len(score))
        val_mask=rng.permutation(len(baseline))<val_budget
        test_mask=rng.permutation(len(score))<test_budget
    baseline=np.where(val_mask,weights@validation,baseline)
    score=np.where(test_mask,weights@test,score)
    return score,baseline,test_mask


def fuse(run, members, method, progress, normalization="p95", fixed_weights=None, influence=1.0,seed=42):
    tables = [read_predictions(path / "predictions.csv") for path in members]
    if any(table.keys() != tables[0].keys() for table in tables[1:]):
        raise ValueError("Fusion members scored different recordings")
    calibration = [validation_stats(path / "events.jsonl") for path in members]
    references = [validation_scores(path / "validation_scores.csv") for path in members] if normalization != "p95" else []
    sections = sorted({key[:2] for key in tables[0]})
    predictions, metrics, parameters, validation_rows = [], [], [], []
    routed=method in ("route_adaptive","route_fixed","route_matched")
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
            files = [bank[machine, section] for bank in references]
            if (routed or method in ("bounded","positive")) and any(bank.keys()!=files[0].keys() for bank in files[1:]):
                raise ValueError("Conditional fusion requires matched normal-validation clips")
            anchors = [np.array([bank[key] for key in sorted(bank)]) for bank in files]
            calibrated = [calibrate(branch, bank, normalization) for branch, bank in zip(raw, anchors, strict=True)]
            normalized = np.stack([values for values, _, _ in calibrated])
            scales = [(center, scale) for _, center, scale in calibrated]
        caps = np.zeros(len(members))
        matched = normalization != "p95" and all(bank.keys()==files[0].keys() for bank in files[1:])
        if matched:
            validation = np.stack([calibrate(bank,bank,normalization)[0] for bank in anchors])
        if routed:
            scores,valid_score,selected=routed_scores(validation,normalized,weights,influence,method,seed)
        elif method in ("bounded", "positive"):
            gaps = validation[1:] - validation[0]
            caps[1:] = np.maximum(np.quantile(np.abs(gaps), 0.8, axis=1) * influence, 1e-8)
            differences = normalized[1:] - normalized[0]
            if method == "positive":
                differences = np.maximum(differences, 0)
            scores = normalized[0] + weights[1:] @ (caps[1:, None] * np.tanh(differences / caps[1:, None]))
        else:
            scores = weights @ normalized
        if matched:
            if method in ("bounded","positive"):
                diffs = np.maximum(gaps,0) if method=="positive" else gaps
                valid_score=validation[0]+weights[1:] @ (caps[1:,None]*np.tanh(diffs/caps[1:,None]))
            elif not routed:
                valid_score=weights @ validation
            validation_rows.extend(dict(machine=machine,section=section,file=filename,
                                        domain=filename.split("_")[2],score=float(score))
                                   for filename,score in zip(sorted(files[0]),valid_score,strict=True))
        rows = [{**tables[0][key], "label": int(tables[0][key]["label"]), "score": float(score)}
                for key, score in zip(keys, scores, strict=True)]
        if routed:
            for row,decision in zip(rows,selected,strict=True):
                row["refined"]=int(decision)
        predictions.extend(rows)
        measured = metrics_for_section(rows, "dcase")
        if routed:
            measured["refined_fraction"]=float(selected.mean())
        metrics.append({"machine": machine, "section": section, "clips": len(rows), **measured})
        parameters.extend({"machine": machine, "section": section, "member": path.name,
                           "validation_mean": float(avg), "validation_p95": float(quantile),
                           "normalization": normalization, "center": float(center), "scale": float(scale),
                           "weight": float(weight), "influence_cap": float(cap)}
                          for path, (avg, quantile), (center, scale), weight, cap
                          in zip(members, normal, scales, weights, caps, strict=True))
        progress.emit("evaluate", machine=machine, section=section, current=index,
                      total=len(sections), unit="section", **measured)
    write_csv(run / "predictions.csv", predictions)
    write_csv(run / "metrics.csv", metrics)
    write_csv(run / "calibration.csv", parameters)
    if validation_rows:
        write_csv(run/"validation_scores.csv",validation_rows)
    write_json(run / "summary.json", {"sections": len(sections), "test_clips": len(predictions),
                                      **summarize(metrics)})


def run_fusion(name, members, split, seed, *, method="equal", normalization="p95", weights=None, influence=1.0):
    if method in ("bounded","positive","route_adaptive","route_fixed","route_matched") and normalization == "p95":
        raise ValueError("Conditional fusion requires raw normal-validation scores")
    root = Path(os.getenv("ACOUSTIC_RUN_ROOT", "artifacts/research/runs")) / "dcase2026" / split
    members = [latest(root, member, seed, require_validation=normalization != "p95") for member in members]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = root / f"{stamp}_{name}_s{seed}"
    run.mkdir()
    info = {"dataset": "dcase2026", "split": split, "experiment": name, "seed": seed,
            "model": "fusion", "method": method, "normalization": normalization,
            "weights": weights, "influence": influence, "id": run.name, "pid": os.getpid(),
            "status": "running", "epochs": 0, "members": [member.name for member in members],
            "note": "Per-machine normal-validation calibration followed by clip-wise score fusion."}
    write_json(run / "config.json", info)
    write_json(run / "run.json", info)
    progress = Progress(run)
    progress.emit("started")
    print(f"Run: {run}", flush=True)
    try:
        fuse(run, members, method, progress, normalization, weights, influence, seed)
    except (Exception, KeyboardInterrupt) as exc:
        progress.emit("failed", error=str(exc))
        write_json(run / "run.json", {**info, "status": "failed", "error": str(exc)})
        raise
    progress.emit("complete")
    write_json(run / "run.json", {**info, "status": "complete"})
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("members", nargs="+")
    parser.add_argument("--split", required=True, choices=("dev", "eval"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--method", choices=("equal", "relative_spread", "bounded", "positive","route_adaptive","route_fixed","route_matched"), default="equal")
    parser.add_argument("--normalization", choices=("p95", "zscore", "iqr", "quantile"), default="p95")
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--influence", type=float, default=1.0)
    args = parser.parse_args()
    if args.weights and (len(args.weights) != len(args.members) or not all(weight > 0 for weight in args.weights)):
        parser.error("Provide one positive weight per member")
    run_fusion(args.name, args.members, args.split, args.seed, method=args.method, normalization=args.normalization,
               weights=args.weights, influence=args.influence)


if __name__ == "__main__":
    main()
