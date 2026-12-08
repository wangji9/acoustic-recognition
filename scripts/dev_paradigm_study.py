"""Reproduce the Dev-only paradigm ablations and export progress from completed runs."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

from five_paradigm_study import fits
from six_direction_study import SEEDS, completed
from report_six_directions import save


def variants():
    for family, model in (("P1", "transition_ar"), ("P2", "transition_diffusion")):
        for joint in (False, True):
            scoring = "StateAndFuture" if joint else "Future"
            yield f"{family}-StereoSpectrum-{model}-{scoring}", dict(model=model, feature="stereo_periodograms",
                  channels="paired", lag=2, ridge=0.05, mixtures=8, components=24, state_evidence=joint)
    for routing in ("aligned", "shuffled"):
        yield "P3-CLAP-TextSubspaces-" + routing, dict(model="semantic_experts", feature="clap", channels="near",
              components=32, routing=routing, temperature=0.05)
    for policy, budget in (("uniform", 4), ("adaptive", 4), ("adaptive", 8)):
        yield f"P4-NA-BEATs-SequentialGain-{policy}{budget}", dict(model="sequential_bands",
              feature="dcase2026_nabeats_seed0_grid", channels="bands_rdp4", mixtures=8, components=12,
              policy=policy, query_budget=budget)
    for invariant in (False, True):
        label = "Intervention" if invariant else "PCA"
        yield "P5-BEATs-PairedMetric-" + label, dict(model="intervention_metric", feature="beats_intervention_segments",
              channels="paired", invariant=invariant, components=48)


def report_rows(root, names):
    runs = completed(root)
    rows = []
    for name in names:
        group = runs.get(name, {})
        if not all(seed in group for seed in SEEDS):
            continue
        row = dict(split="dev", method=name, runs=len(SEEDS))
        for metric in ("omega", "auc_source", "auc_target", "pauc"):
            values = [100 * group[seed][1][metric] for seed in SEEDS]
            row[metric + "_mean_pct"] = mean(values)
            row[metric + "_sd_pct"] = stdev(values)
        rows.append(row)
    return rows


def transported():
    for name, config in variants():
        if any(x in name for x in ("-Future", "-aligned", "-adaptive4", "-Intervention")):
            option = "latent_band_domain" if config["model"] == "sequential_bands" else "latent_transport"
            yield name + "-DomainTransport", {**config, option: True}


def configs(report, candidates):
    directory = report / "configs"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, model in candidates:
        cfg = dict(dataset="dcase2026", epochs=0, feature_batch_size=16, experiment=name, **model)
        paths[name] = directory / (name + ".toml")
        paths[name].write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in cfg.items()))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--transport", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026/dev"
    paths = configs(args.report, transported() if args.transport else variants())
    fits(root, paths, args.workers)
    save(args.report / "comparison.csv", report_rows(root, sorted(f.stem for f in (args.report / "configs").glob("*.toml"))))
