"""Run, replay and summarize normal-only anomalous-sound experiments."""

import argparse
import csv
import json
import os
import tomllib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from .benchmark_data import filename_label, labels_from_names, sections
from .evaluation import metrics_for_section, score_clips, summarize
from .features import extract, select_channels
from .models import crisp_ad
from .progress import Progress, write_json
from .training import fit_model
from .validation import holdout


DEFAULTS = {
    "split": "dev", "seed": 42, "model": "knn", "feature": "logmel",
    "channels": "near", "k": 5, "validation_fraction": 0.1,
    "epochs": 0, "bottleneck": 16, "learning_rate": 0.001,
    "batch_size": 64, "feature_batch_size": 48, "note": "",
    "reference": "none", "reference_weight": 0.25,
    "prototypes": 16, "components": 16, "prior_strength": 4,
    "density_strength": 0.5, "aggregation": "mean", "adapter_width": 96,
    "context": "transformer", "position": True, "patch_context": 1,
    "early_stop_patience": 0, "early_stop_min_epochs": 0, "early_stop_relative_delta": 0.0,
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def section_features(paths, config, device, cache_file, progress, phase, scope):
    cached = cache_file is not None and cache_file.exists()
    record = progress.features(phase, scope, cached)
    if cached:
        features = np.load(cache_file)
        record(len(paths), len(paths))
    else:
        features = extract(paths, config["feature"], device, config["feature_batch_size"], record)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            pending = cache_file.with_suffix(f".{os.getpid()}.npy")
            np.save(pending, features)
            pending.replace(cache_file)
    return select_channels(features, config["channels"])


def execute(config, run, data_root, cache_root, project, device, stage, keep_checkpoints, progress):
    dataset, split = config["dataset"], config["split"]
    benchmark = list(sections(data_root, dataset, split))
    for section in benchmark:
        if not section.train or not section.test:
            raise FileNotFoundError(f"{dataset}/{split}/{section.key}: missing WAVs under {data_root}")

    cache = cache_root / dataset / split / config["feature"] if cache_root else None
    def input_features(section, part, scope):
        def load_feature(name, channels):
            location = cache_root/dataset/split/name/(section.key+"-"+part+".npy") if cache_root else None
            return section_features(getattr(section,part), {**config,"feature":name,"channels":channels},
                                    device,location,progress,part+"_features",scope)
        main = load_feature(config["feature"], config["channels"])
        if config.get("paired_feature"):
            second = load_feature(config["paired_feature"], config["channels"])
            return np.concatenate((main,second),axis=-1)
        return main
    checkpoints = run / "checkpoints"
    fitted = {}
    if stage in ("train", "train-test"):
        if keep_checkpoints:
            checkpoints.mkdir()
        history, membership, validation_scores, calibration_audit = [], [], [], []
        for index, section in enumerate(benchmark, 1):
            scope = {"machine": section.machine, "section": section.number,
                     "section_index": index, "section_total": len(benchmark)}
            train, val = holdout(section.train, config["validation_fraction"], config["seed"])
            domains = np.array([wav.name.split("_")[2] for wav in section.train])
            features = input_features(section, "train", scope)
            teacher = None
            if config.get("teacher_feature"):
                name = config["teacher_feature"]
                teacher = section_features(section.train, {**config, "feature": name, "channels": "near"}, device,
                                           cache.parent / name / f"{section.key}-train.npy" if cache else None,
                                           progress, "train_features", scope)
            progress.emit("train", **scope, current=0, total=config["epochs"] or len(train),
                          unit="epoch" if config["epochs"] else "clip", train_clips=len(train),
                          validation_clips=len(val))
            state, losses = fit_model(
                features, train, val, config, device,
                lambda row: progress.emit("epoch", **scope, **row, current=row["epoch"],
                                          total=config["epochs"], unit="epoch"),
                lambda epoch: progress.emit("validate", **scope, current=epoch,
                                            total=config["epochs"], unit="epoch"),
                lambda epoch: progress.emit("train", **scope, current=epoch - 1,
                                            total=config["epochs"], unit="epoch"),
                domains=domains, teacher=teacher, conditions=[wav.stem.split("_", 6)[-1] for wav in section.train]
                if "condition_labels" in config else None,
            )
            if losses:
                state["trained_epochs"] = len(losses)
                state["stop_reason"] = "patience" if len(losses) < config["epochs"] else "epoch_limit"
            progress.emit("validate", **scope, current=0, total=len(val), unit="clip")
            normal_scores = score_clips(features[val], state, config, device)
            validation_scores.extend({"machine": section.machine, "section": section.number,
                                      "file": section.train[i].name, "domain": domains[i], "score": float(score)}
                                     for i, score in zip(val, normal_scores, strict=True))
            progress.emit("validation_scores", **scope, current=len(val), total=len(val), unit="clip",
                          normal_score_mean=float(normal_scores.mean()),
                          normal_score_p95=float(np.quantile(normal_scores, 0.95)))
            if keep_checkpoints:
                torch.save(state, checkpoints / f"{section.key}.pt")
            calibration_audit.extend(dict(machine=section.machine,section=section.number,**row)
                                     for row in state.get("calibration_audit",[]))
            if stage == "train-test":
                fitted[section.key] = state
            history.extend({"machine": section.machine, "section": section.number, **row} for row in losses)
            for role, indices in (("train", train), ("validation", val)):
                membership.extend({"machine": section.machine, "section": section.number,
                                   "role": role, "file": section.train[index].relative_to(data_root).as_posix()}
                                  for index in indices)
            print(f"{section.key}: fit {len(train)} normal clips, {len(val)} validation clips", flush=True)
            progress.emit("fitted", **scope, current=index, total=len(benchmark), unit="section",
                          trained_epochs=state.get("trained_epochs"), selected_epoch=state.get("best_epoch"),
                          stop_reason=state.get("stop_reason"))
        write_csv(run / "split_manifest.csv", membership)
        write_csv(run / "validation_scores.csv", validation_scores)
        if history:
            write_csv(run / "history.csv", history)
        if calibration_audit:
            write_csv(run/"calibration_audit.csv",calibration_audit)
    if stage == "train":
        return

    references = labels_from_names(dataset, split, project)
    predictions, rows = [], []
    for index, section in enumerate(benchmark, 1):
        scope = {"machine": section.machine, "section": section.number,
                 "section_index": index, "section_total": len(benchmark)}
        test = input_features(section, "test", scope)
        state = (torch.load(checkpoints / f"{section.key}.pt", map_location="cpu", weights_only=True)
                 if stage == "test" else fitted.pop(section.key))
        progress.emit("score", **scope, current=0, total=len(section.test), unit="clip")
        if "routing" in config and config["model"]=="crisp_ad":
            scores,refined=crisp_ad.evidence(test,state,config,device)
        else:
            scores=score_clips(test,state,config,device)
            refined=None
        progress.emit("score", **scope, current=len(section.test), total=len(section.test), unit="clip")
        section_rows = []
        for path, score in zip(section.test, scores, strict=True):
            domain, label = (references[section.machine, path.name] if split == "eval"
                             else filename_label(path.name))
            section_rows.append({"machine": section.machine, "section": section.number, "file": path.name,
                                 "domain": domain, "label": label, "score": float(score)})
        predictions.extend(section_rows)
        metrics = metrics_for_section(section_rows, "mimii_due" if dataset == "mimii_due" else "dcase")
        if refined is not None:
            metrics["refined_fraction"]=float(refined.mean())
            for row,decision in zip(section_rows,refined,strict=True):
                row["refined"]=int(decision)
        rows.append({"machine": section.machine, "section": section.number, "clips": len(section.test),
                     "selected_epoch": state.get("best_epoch"), "trained_epochs": state.get("trained_epochs"),
                     "stop_reason": state.get("stop_reason"), **metrics})
        progress.emit("evaluate", **scope, **metrics, current=index, total=len(benchmark), unit="section")
        print(f"{section.key}: scored {len(section.test)} clips", flush=True)
    write_csv(run / "predictions.csv", predictions)
    write_csv(run / "metrics.csv", rows)
    write_json(run / "summary.json", {"sections": len(rows), "test_clips": len(predictions), **summarize(rows)})


def reports(run_root):
    runs, groups = [], defaultdict(dict)
    for status_path in sorted(run_root.glob("*/*/*/run.json"), reverse=True):
        info = json.loads(status_path.read_text(encoding="utf-8"))
        summary = status_path.with_name("summary.json")
        if info["status"] == "complete":
            info.update(json.loads(summary.read_text(encoding="utf-8")))
            group = (info["dataset"], info["split"], info["experiment"])
            groups[group].setdefault(info["seed"], info)
        runs.append(info)
    grouped = []
    for (dataset, split, experiment), seeds in sorted(groups.items()):
        estimates = {}
        for metric in ("auc_source", "auc_target", "pauc", "omega"):
            values = [row[metric] for row in seeds.values()]
            estimates[f"{metric}_mean"] = mean(values)
            estimates[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        grouped.append({"dataset": dataset, "split": split, "experiment": experiment,
                        "seeds": sorted(seeds), **estimates})
    return {"runs": runs, "groups": grouped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path,
                        default=Path(os.getenv("ACOUSTIC_RUN_ROOT", "artifacts/research/runs")))
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("run")
    new.add_argument("config", type=Path)
    new.add_argument("--split", choices=("dev", "eval"))
    new.add_argument("--seed", type=int)
    new.add_argument("--train-only", action="store_true")
    new.add_argument("--keep-checkpoints", action="store_true")
    replay = commands.add_parser("test")
    replay.add_argument("run", type=Path)
    commands.add_parser("report")
    for command in (new, replay):
        command.add_argument("--data-root", type=Path, default=Path(os.getenv("ACOUSTIC_DATA_ROOT", "data")))
        command.add_argument("--cache-root", type=Path, default=os.getenv("ACOUSTIC_FEATURE_CACHE"))
        command.add_argument("--project", type=Path, default=Path.cwd())
        command.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "report":
        print(json.dumps(reports(args.run_root), ensure_ascii=False, indent=2))
        return

    if args.command == "run":
        if args.config.suffix==".json":
            overrides=json.loads(args.config.read_text(encoding="utf-8"))
        else:
            with args.config.open("rb") as stream:
                overrides=tomllib.load(stream)
        config={**DEFAULTS,**overrides}
        if args.seed is not None:
            config["seed"] = args.seed
        if args.split is not None:
            config["split"] = args.split
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        name = f"{stamp}_{config['experiment']}_s{config['seed']}"
        run = args.run_root / config["dataset"] / config["split"] / name
        run.mkdir(parents=True)
        write_json(run / "config.json", config)
        stage = "train" if args.train_only else "train-test"
        keep_checkpoints = args.train_only or args.keep_checkpoints
    else:
        run = args.run
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if not (run / "checkpoints").is_dir():
            parser.error("test requires a run created with --train-only or --keep-checkpoints")
        stage = "test"
        keep_checkpoints = True

    torch.set_num_threads(2)
    device = torch.device(args.device)
    info = {**config, "id": run.name, "status": "running", "device": str(device),
            "torch": torch.__version__, "data_root": str(args.data_root.resolve()),
            "keep_checkpoints": keep_checkpoints, "pid": os.getpid(), "stage": stage}
    write_json(run / "run.json", info)
    progress = Progress(run)
    progress.emit("started", stage=stage)
    print(f"Run: {run}", flush=True)
    try:
        execute(config, run, args.data_root, args.cache_root, args.project, device, stage,
                keep_checkpoints, progress)
    except (Exception, KeyboardInterrupt) as exc:
        progress.emit("failed", error=str(exc))
        write_json(run / "run.json", {**info, "status": "failed", "error": str(exc)})
        raise
    status = "trained" if stage == "train" else "complete"
    progress.emit(status)
    write_json(run / "run.json", {**info, "status": status})


if __name__ == "__main__":
    main()
