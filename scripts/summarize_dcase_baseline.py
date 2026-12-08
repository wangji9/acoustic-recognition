"""Validate completed DCASE baseline runs and summarize the official metrics.

Run with the same Python environment as scripts/run_dcase_baseline.py.
Evaluation labels are read from the upstream released filename mapping; WAVs
are never renamed. All metrics use the official source/target AUC masks.
"""

import argparse
import csv
import fcntl
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from scipy.stats import hmean


PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT / "reference-repos/dcase-official-baseline"
WORK = PROJECT / "artifacts/dcase-baseline"
SCORES = ("MSE", "MAHALA")
METRICS = ("AUCsource", "AUCtarget", "pAUC")
ALL_METRICS = ("AUC", *METRICS, "pAUCsource", "pAUCtarget", "precision", "recall", "F1",
               "precision_source", "recall_source", "F1_source",
               "precision_target", "recall_target", "F1_target")
MAX_FPR = 0.1
HMEAN_EPSILON = sys.float_info.epsilon
EVALUATOR_REPOSITORY = "https://github.com/nttcslab/dcase2026_task2_evaluator"
EVALUATOR_SOURCE = "dcase2026_task2_evaluator.py"
LOSS_COLUMNS = ("loss", "val_loss", "recon_loss", "recon_loss_source", "recon_loss_target")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def only(paths, description):
    paths = list(paths)
    require(len(paths) == 1, f"Expected one {description}, found {paths}")
    return paths[0]


def finite(value, description):
    value = float(value)
    require(math.isfinite(value), f"Non-finite {description}")
    return value


def read_values(path, expected, decisions=False):
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))
    require(len(rows) == 200, f"{path}: expected 200 rows, found {len(rows)}")
    require(all(len(row) == 2 for row in rows), f"{path}: expected two columns")
    require(len({row[0] for row in rows}) == 200, f"{path}: duplicate filenames")
    require({row[0] for row in rows} == expected, f"{path}: filenames differ from input WAVs")
    result = {}
    for name, raw in rows:
        if decisions:
            require(raw in ("0", "1"), f"{path}: invalid binary decision {raw!r}")
            result[name] = int(raw)
        else:
            result[name] = finite(raw, f"score in {path}")
    return result


def filename_label(name):
    fields = name.split("_")
    require(len(fields) > 4 and fields[:2] == ["section", "00"],
            f"Unexpected labelled filename: {name}")
    require(fields[2] in ("source", "target") and fields[3] == "test"
            and fields[4] in ("normal", "anomaly"), f"Invalid domain/label: {name}")
    return fields[2], int(fields[4] == "anomaly")


def eval_labels(path, machines):
    labels = {}
    current = None
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            if len(row) == 1:
                current = row[0].strip()
                require(current in machines and current not in labels,
                        f"Unexpected/duplicate evaluation machine in {path}: {current}")
                labels[current] = {}
            else:
                require(len(row) == 2 and current is not None, f"Invalid mapping row: {row}")
                original, labelled = row
                require(original not in labels[current], f"Duplicate evaluation filename: {original}")
                labels[current][original] = filename_label(labelled)
    require(set(labels) == set(machines), f"Evaluation mapping machines differ: {path}")
    return labels


def calculate(values, decisions, labels):
    names = sorted(values)
    require(set(labels) == set(names), "Label mapping and score filenames differ")
    domains = np.array([labels[name][0] for name in names])
    truth = np.array([labels[name][1] for name in names], dtype=int)
    prediction = np.array([values[name] for name in names], dtype=float)
    binary = np.array([decisions[name] for name in names], dtype=int)
    source = domains == "source"
    target = domains == "target"
    require(int(source.sum()) == 100 and int(target.sum()) == 100,
            "Expected 100 source and 100 target test WAVs")
    require(all(set(truth[mask]) == {0, 1} for mask in (source, target)),
            "Both normal and anomaly labels are required in each domain")
    source_auc = source | (truth == 1)
    target_auc = target | (truth == 1)
    result = {
        "AUC": float(roc_auc_score(truth, prediction)),
        "AUCsource": float(roc_auc_score(truth[source_auc], prediction[source_auc])),
        "AUCtarget": float(roc_auc_score(truth[target_auc], prediction[target_auc])),
        "pAUC": float(roc_auc_score(truth, prediction, max_fpr=MAX_FPR)),
        "pAUCsource": float(roc_auc_score(truth[source], prediction[source], max_fpr=MAX_FPR)),
        "pAUCtarget": float(roc_auc_score(truth[target], prediction[target], max_fpr=MAX_FPR)),
    }
    for domain, mask in (("", np.ones(len(truth), dtype=bool)), ("source", source), ("target", target)):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth[mask], binary[mask], average="binary", zero_division=0)
        suffix = f"_{domain}" if domain else ""
        result.update({f"precision{suffix}": float(precision),
                       f"recall{suffix}": float(recall), f"F1{suffix}": float(f1)})
    require(all(math.isfinite(value) and 0 <= value <= 1 for value in result.values()),
            "Metrics must be finite and between zero and one")
    return result


def validate_roc(path, calculated):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = only((row for row in rows if row["section"] == "00"), f"section 00 row in {path}")
    columns = {"AUCsource": "AUC (source)", "AUCtarget": "AUC (target)", "pAUC": "pAUC",
               "pAUCsource": "pAUC (source)", "pAUCtarget": "pAUC (target)"}
    for domain in ("source", "target"):
        columns.update({f"precision_{domain}": f"precision ({domain})",
                        f"recall_{domain}": f"recall ({domain})",
                        f"F1_{domain}": f"F1 score ({domain})"})
    require(set(columns.values()) <= set(row), f"Missing ROC metric columns in {path}")
    for metric, column in columns.items():
        value = finite(row[column], f"{column} in {path}")
        require(math.isclose(value, calculated[metric], rel_tol=1e-10, abs_tol=1e-10),
                f"{path}: {column} differs from score recomputation: {value} vs {calculated[metric]}")


def load_weights(path):
    require(path.is_file() and path.stat().st_size > 0, f"Missing/empty weights file: {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Cannot read weights safely on CPU: {path}: {exc}") from exc


def validate_state(state, path):
    require(isinstance(state, dict) and bool(state), f"Empty/invalid state dict in {path}")
    for name, tensor in state.items():
        require(isinstance(name, str) and isinstance(tensor, torch.Tensor),
                f"Invalid state dict entry {name!r} in {path}")
        require(tensor.device.type == "cpu" and tensor.layout == torch.strided and tensor.numel() > 0,
                f"Invalid/empty tensor {name!r} in {path}")
        if tensor.is_floating_point() or tensor.is_complex():
            require(bool(torch.isfinite(tensor).all()), f"Non-finite tensor {name!r} in {path}")


def validate_training(run, mode, machine, epochs):
    suffix = "_Eval" if mode == "eval" else ""
    name = f"DCASE2023T2-AE_DCASE2026T2{machine}_id(0_){suffix}_seed13711"
    model = run / "models/saved_model/baseline" / f"{name}.pth"
    checkpoint_path = run / "models/checkpoint/baseline" / name / "checkpoint.tar"
    state = load_weights(model)
    checkpoint = load_weights(checkpoint_path)
    validate_state(state, model)
    require(isinstance(checkpoint, dict), f"Invalid checkpoint structure: {checkpoint_path}")
    require({"epoch", "model_state_dict", "optimizer_state_dict", "loss"} <= set(checkpoint),
            f"Missing final checkpoint fields in {checkpoint_path}")
    # The upstream loop stores its one-based final epoch in checkpoint.tar.
    require(type(checkpoint["epoch"]) is int and checkpoint["epoch"] == epochs,
            f"{checkpoint_path}: expected final epoch {epochs}, found {checkpoint['epoch']!r}")
    finite(checkpoint["loss"], f"checkpoint loss in {checkpoint_path}")
    checkpoint_state = checkpoint["model_state_dict"]
    validate_state(checkpoint_state, checkpoint_path)
    require(set(state) == set(checkpoint_state),
            f"Model/checkpoint state dict keys differ for {mode}/{machine}")
    for key, tensor in state.items():
        other = checkpoint_state[key]
        require(tensor.shape == other.shape and tensor.dtype == other.dtype,
                f"Model/checkpoint tensor shape or dtype differs for {mode}/{machine}: {key}")
        require(torch.equal(tensor, other),
                f"Model/checkpoint weights differ for {mode}/{machine}: {key}")
    log = run / "logs/baseline" / name / "log.csv"
    require(log.is_file(), f"Missing training log: {log}")
    with log.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    require(fields == list(LOSS_COLUMNS), f"{log}: expected the five official loss columns, found {fields}")
    require(len(rows) == epochs, f"{log}: expected {epochs} epochs, found {len(rows)}")
    for number, row in enumerate(rows, 1):
        require(set(row) == set(fields), f"Invalid columns in {log} epoch {number}")
        for column in fields:
            finite(row[column], f"{column} in {log} epoch {number}")
    return {"model": str(model.relative_to(run)), "checkpoint": str(checkpoint_path.relative_to(run)),
            "checkpoint_epoch": checkpoint["epoch"], "state_tensors": len(state),
            "weights_match_checkpoint": True, "training_log": str(log.relative_to(run)),
            "epochs": len(rows), "loss_columns": fields}


@contextmanager
def completed_run(run, machines):
    require(run.is_dir(), f"Missing run directory: {run}")
    lock_path = run / ".lock"
    require(lock_path.is_file(), f"Missing runner lock: {lock_path}")
    # Hold the existing runner lock throughout validation and all final writes.
    # Exclusive mode also prevents concurrent summarizers sharing temp filenames.
    with lock_path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Refusing final summary while run lock is held: {run}. "
                               "Wait for the runner to finish.") from exc
        try:
            expected = {f"{mode}-{machine}.ok" for mode, names in machines.items() for machine in names}
            found = {path.name for path in (run / "machine-logs").glob("*.ok") if path.is_file()}
            require(found == expected,
                    f"Run is incomplete: missing completion markers {sorted(expected - found)}; "
                    f"unexpected markers {sorted(found - expected)}")
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def official_hmean(values):
    """Match the official evaluator's epsilon clipping before scipy hmean."""
    values = np.asarray(list(values), dtype=float)
    require(values.size > 0 and bool(np.isfinite(values).all()),
            "Harmonic mean requires at least one finite metric")
    require(bool(((values >= 0) & (values <= 1)).all()),
            "Harmonic mean metrics must be between zero and one")
    return float(hmean(np.maximum(values, HMEAN_EPSILON), axis=None))


def global_metrics(rows):
    result = {}
    for score in SCORES:
        selected = [row for row in rows if row["score"] == score]
        values = [row[metric] for row in selected for metric in METRICS]
        official_score = official_hmean(values)
        result[score] = {
            **{metric: official_hmean(row[metric] for row in selected) for metric in ALL_METRICS},
            "hmean_all": official_score,
            "official_score": official_score,
            "metric_values": len(values), "machines": len(selected),
            "aggregation": "Each metric is the harmonic mean across machines; hmean_all/official_score combine all machine x 3 primary metrics (AUCsource, AUCtarget, pAUC). Values are clipped at sys.float_info.epsilon before harmonic means.",
        }
    return result


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("machine", "score", *METRICS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_official_csv(path, rows, aggregated, *, percent=False):
    """Export explicit raw/percent metrics and a harmonic mean row per score.

    The source and target pAUC columns below are supplemental domain-only
    diagnostics. The official source/target result tables both repeat pAUC,
    which is evaluated jointly on all 200 test samples.
    """
    temporary = path.with_suffix(".csv.tmp")
    fields = ("machine", "score", *ALL_METRICS, "hmean_all", "value_scale")
    scale = 100.0 if percent else 1.0
    units = "percent" if percent else "fraction"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for score in SCORES:
            for row in (row for row in rows if row["score"] == score):
                metrics = {metric: row[metric] * scale for metric in ALL_METRICS}
                writer.writerow({"machine": row["machine"], "score": score, **metrics,
                                 "hmean_all": official_hmean(row[metric] for metric in METRICS) * scale,
                                 "value_scale": units})
            metrics = {metric: aggregated[score][metric] * scale for metric in ALL_METRICS}
            writer.writerow({"machine": "harmonic_mean", "score": score, **metrics,
                             "hmean_all": aggregated[score]["hmean_all"] * scale,
                             "value_scale": units})
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run = WORK / f"epochs-{args.epochs}"
    machines = {}
    for mode, expected in (("dev", 7), ("eval", 5)):
        config = BASELINE / "datasets" / f"machine_type_2026_{mode}.yaml"
        machines[mode] = list(yaml.safe_load(config.read_text())["DCASE2026T2"]["machine_type"])
        require(len(machines[mode]) == expected, f"Expected {expected} {mode} machines")
    with completed_run(run, machines):
        mapping_path = BASELINE / "datasets/eval_data_list_2026.csv"
        released_labels = eval_labels(mapping_path, machines["eval"])
        rows = {"dev": [], "eval": []}
        checks = []
        for mode in ("dev", "eval"):
            for machine in machines[mode]:
                inputs = WORK / "data/dcase2026t2" / f"{mode}_data/raw" / machine
                expected = {path.name for path in (inputs / "test").glob("*.wav") if path.is_file()}
                require(len(expected) == 200, f"{inputs}: expected 200 test WAVs")
                require(sum(path.is_file() for path in (inputs / "train").glob("*.wav")) == 1000,
                        f"{inputs}: expected 1000 training WAVs")
                labels = ({name: filename_label(name) for name in expected} if mode == "dev"
                          else released_labels[machine])
                training = validate_training(run, mode, machine, args.epochs)
                for score in SCORES:
                    directory = run / "results" / f"{mode}_data" / f"baseline_{score}"
                    score_path = only(directory.glob(f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"),
                                      f"{mode}/{machine}/{score} score CSV")
                    decision_path = only(directory.glob(f"decision_result_DCASE2026T2{machine}_section_00_test_*.csv"),
                                         f"{mode}/{machine}/{score} decision CSV")
                    values = read_values(score_path, expected)
                    decisions = read_values(decision_path, expected, decisions=True)
                    calculated = calculate(values, decisions, labels)
                    if mode == "dev":
                        roc = only(directory.glob(f"result_DCASE2026T2{machine}_test_*_roc.csv"),
                                   f"{machine}/{score} ROC CSV")
                        validate_roc(roc, calculated)
                    rows[mode].append({"machine": machine, "score": score, **calculated})
                checks.append({"mode": mode, "machine": machine, "train_wavs": 1000, "test_wavs": 200,
                               "score_csvs": 2, "decision_csvs": 2, **training})
        smoke = args.epochs == 1
        summary = {
            "epochs": args.epochs, "smoke": smoke, "validated": True,
            "note": ("One-epoch smoke test verifies the pipeline only; these metrics do not support formal performance conclusions."
                     if smoke else "Metrics from the completed configured training run."),
            "metric_definition": {
                "AUC": "roc_auc_score jointly on all 200 samples",
                "AUCsource": "roc_auc_score on source normal samples and all anomalies",
                "AUCtarget": "roc_auc_score on target normal samples and all anomalies",
                "pAUC": "sklearn standardized partial AUC on all 200 samples",
                "max_fpr": MAX_FPR,
                "domain_pAUC": "computed separately on each domain's 100 samples",
                "official_domain_table_pAUC": "Both source and target tables repeat the joint pAUC on all 200 samples, not pAUCsource or pAUCtarget.",
                "precision_recall_F1": "from existing decision CSVs at the upstream training-derived threshold",
                "precision_recall_F1_overall": "computed jointly on all 200 samples; suffixed source/target metrics use the corresponding 100 samples",
                "official_score": "harmonic mean of AUCsource, AUCtarget and joint pAUC across all machines (21 values for dev; 15 for eval)",
                "harmonic_mean_epsilon": HMEAN_EPSILON,
                "raw_scale": "fraction (0 to 1); multiply by 100 for website percentages",
                "official_evaluator_repository": EVALUATOR_REPOSITORY,
                "official_evaluator_source": EVALUATOR_SOURCE,
                "upstream_source": "networks/dcase2023t2_ae/dcase2023t2_ae.py",
            },
            "evaluation_labels": str(mapping_path.relative_to(PROJECT)),
            "validation": {"machines": len(checks), "models": len(checks), "score_csvs": len(checks) * 2,
                           "decision_csvs": len(checks) * 2, "dev_roc_csvs": 14,
                           "score_rows": len(checks) * 2 * 200, "training_logs": len(checks),
                           "checkpoints": len(checks), "completion_markers": len(checks),
                           "runner_lock_held_during_validation": True},
            "global": {mode: global_metrics(rows[mode]) for mode in rows},
            "details": rows, "checks": checks,
        }
        for mode in rows:
            write_csv(run / f"summary-{mode}.csv", rows[mode])
            write_official_csv(run / f"summary-{mode}-official.csv", rows[mode], summary["global"][mode])
            write_official_csv(run / f"summary-{mode}-official-percent.csv", rows[mode],
                               summary["global"][mode], percent=True)
        temporary = run / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + chr(10))
        os.replace(temporary, run / "summary.json")
        print(json.dumps({key: summary[key] for key in ("epochs", "smoke", "note", "validation", "global")},
                         indent=2, allow_nan=False))
        print(f"Validated summaries: {run / 'summary-dev.csv'}, {run / 'summary-eval.csv'}, {run / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        sys.exit(1)
