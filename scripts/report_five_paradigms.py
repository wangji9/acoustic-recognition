"""Export every five-paradigm trial, optimization choice, convergence and aligned predictions."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

import numpy as np

from five_paradigm_study import REFERENCE
from lab_data import METRICS
from report_frequency_refinement import paired_change
from report_six_directions import machine_metrics, read_rows, save, trainings
from six_direction_study import SEEDS, completed


def export(report):
    plan = json.loads((report / "frozen-eval.json").read_text())
    plan["references"].extend(["clap-prototype", "BEATs-CausalTransformer-AR", "BEATs-Windows-Prototype"])
    all_models = [name for models in plan["models"].values() for name in models]
    names = {split: [*plan["references"], *all_models, *(c["name"] for c in plan[f"{split}_fusions"])]
             for split in ("dev", "eval")}
    refinement = report / "refinement-frozen-eval.json"
    extra = None
    if refinement.is_file():
        extra = json.loads(refinement.read_text())
        for split in names:
            names[split].extend(extra["models"])
            names[split].extend(c["name"] for c in extra[f"{split}_fusions"])
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    overview, per_machine, stopping, paths, optimization, interventions = [], [], [], [], [], []
    for split, methods in names.items():
        trials = completed(root / split)
        for method in methods:
            rows = []
            for seed in SEEDS:
                path, scores = trials[method][seed]
                paths.append(path)
                rows.append(scores)
                context = {"split": split, "method": method, "seed": seed, "run": path.name}
                per_machine.extend({**context, **item} for item in machine_metrics(read_rows(path / "predictions.csv")))
                stopping.extend({**context, **item} for item in trainings(path))
                if method.startswith("P5") and (path / "history.csv").is_file():
                    curves = read_rows(path / "history.csv")
                    for machine in sorted({r["machine"] for r in curves}):
                        curve = [r for r in curves if r["machine"] == machine]
                        best = min(curve, key=lambda row: float(row["validation_loss"]))
                        if "intervention_relative_shift" in best:
                            interventions.append({**context, "machine": machine, "epoch": best["epoch"],
                                                  "intervention_relative_shift": best["intervention_relative_shift"],
                                                  "normal_state_variance": best["normal_state_variance"]})
            row = {"split": split, "method": method, "runs": len(rows)}
            for metric in METRICS:
                values = [100 * item[metric] for item in rows]
                row[f"{metric}_mean_pct"] = mean(values)
                row[f"{metric}_sd_pct"] = stdev(values)
            overview.append(row)
        for family, models in plan["models"].items():
            base = next(r for r in overview if r["split"] == split and r["method"] == models[0])
            selected = next(r for r in overview if r["split"] == split and r["method"] == plan["selected_model"][family])
            optimization.append({"split": split, "paradigm": family, "base": models[0], "selected_on_dev": selected["method"],
                                 "round": 1,
                                 "base_omega": base["omega_mean_pct"], "selected_omega": selected["omega_mean_pct"],
                                 "delta_omega_pp": selected["omega_mean_pct"] - base["omega_mean_pct"]})
            if extra:
                revised = next(r for r in overview if r["split"] == split and r["method"] == extra["selected"][family])
                optimization.append({"split": split, "paradigm": family, "base": models[0], "selected_on_dev": revised["method"],
                                     "round": 2, "base_omega": base["omega_mean_pct"], "selected_omega": revised["omega_mean_pct"],
                                     "delta_omega_pp": revised["omega_mean_pct"] - base["omega_mean_pct"]})
    save(report / "comparison.csv", overview)
    save(report / "metrics-per-machine-and-seed.csv", per_machine)
    save(report / "training-stopping.csv", stopping)
    save(report / "optimization.csv", optimization)
    if interventions:
        save(report / "intervention-diagnostics.csv", interventions)
    # Use identical machine and seed draws for both sides of each paired comparison.
    rng = np.random.default_rng(2026)
    save(report / "paired-deltas.csv", [paired_change(per_machine, name, split, rng, reference=REFERENCE)
                                       for split, methods in names.items() for name in methods if name != REFERENCE])
    return paths


def semantic_evidence(report):
    root = Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"]) / "clap"
    text = np.load(root / "semantic-prompts.npz")["embeddings"]
    text /= np.linalg.norm(text, axis=-1, keepdims=True)
    prompts = json.loads((root / "semantic-prompts.json").read_text())
    files = []
    run_root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    for split in ("dev", "eval"):
        path = completed(run_root / split)["P3-CLAP-TextHypotheses-Base"][SEEDS[0]][0]
        grouped = {}
        for row in read_rows(path / "predictions.csv"):
            grouped.setdefault((row["machine"], row["section"]), []).append(row)
        for (machine, section), rows in grouped.items():
            cache = Path(os.environ["ACOUSTIC_FEATURE_CACHE"]) / "dcase2026" / split / "clap"
            audio = np.load(cache / f"{machine}-{section}-test.npy").reshape(len(rows), -1)
            audio /= np.linalg.norm(audio, axis=-1, keepdims=True)
            similarity = audio @ text.T
            for row, values in zip(rows, similarity, strict=True):
                normal, unusual = values[:4].argmax(), values[4:].argmax()
                files.append({"split": split, "machine": machine, "file": row["file"],
                              "normal_hypothesis": prompts["normal"][normal],
                              "normal_similarity": float(values[normal]),
                              "unusual_hypothesis": prompts["abnormal"][unusual],
                              "unusual_similarity": float(values[unusual + 4])})
    save(report / "semantic-evidence.csv", files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    paths = export(args.report)
    semantic_evidence(args.report)
    subprocess.run([sys.executable, str(Path(__file__).with_name("audit_dcase_outputs.py")),
                    "--data", os.environ["ACOUSTIC_DATA_ROOT"], "--features", os.environ["ACOUSTIC_FEATURE_CACHE"],
                    "--output", str(args.report / "input-output-audit.csv"), *map(str, paths)], check=True)


if __name__ == "__main__":
    main()
