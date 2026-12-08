"""Reproduce the Dev-only paradigm ablations and export progress from completed runs."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, stdev

from five_paradigm_study import fits, fusions
from six_direction_study import SEEDS, completed
from report_six_directions import save
from report_dev_iterations import report as export_diagnostics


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
        cfg = {"dataset": "dcase2026", "epochs": 0, "feature_batch_size": 16, "experiment": name, **model}
        paths[name] = directory / (name + ".toml")
        paths[name].write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in cfg.items()))
    return paths


def patch_models():
    shared = dict(feature="dcase2026_nabeats_seed0_segmentbands", channels="paired", feature_batch_size=8,
                  epochs=160, early_stop_patience=20, early_stop_min_epochs=40, early_stop_relative_delta=0.002,
                  batch_size=96, adapter_width=48, learning_rate=0.0005, aux_weight=1.)
    for family, kind in (("Control", "reference"), ("P1", "future"), ("P2", "diffusion"), ("P3", "language"),
                         ("P4", "acquisition"), ("P5", "intervention")):
        cfg = dict(shared, model="patch_" + kind)
        if kind == "language":
            cfg["teacher_feature"] = "clap"
        if kind == "acquisition":
            cfg["query_budget"] = 4
        yield f"{family}-NA-BEATs-PatchMetric-{kind}", cfg


def cyclic_models():
    shared = dict(feature="stereo_cyclic_bands", channels="segment_band_mean", feature_batch_size=12)
    yield "Control-CyclicSpectrum-NearPrototype", dict(shared, model="prototype", channels="cyclic_near_power")
    yield "Control-CyclicSpectrum-StereoPrototype", dict(shared, model="prototype")
    yield "Control-CyclicSpectrum-StereoLocalDensity", dict(shared, model="local_knn", k=3, density_strength=.75)
    for policy in ("uniform", "adaptive"):
        yield "P4-CyclicSpectrum-SpatialGain-" + policy, dict(shared, model="sequential_bands", components=12,
              mixtures=8, policy=policy, query_budget=4, latent_band_domain=True)


def forecast_density():
    for name, config in variants():
        if name.endswith("-Future"):
            for summary in ("mean","innovation"):
                yield name+"-ClipDensity-"+summary, dict(config,clip_density=summary)


def canonical_views():
    for relation in ("separate","shared","disagreement"):
        yield "P1-NA-BEATs-CyclicCCA-"+relation, dict(model="paired_canonical",relation=relation,
              feature="dcase2026_nabeats_seed0_segmentbands",channels="segment_band_mean",paired_feature="stereo_cyclic_bands",
              components=32,encoder_dim=768,k=3,density_strength=.75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--transport", action="store_true")
    stages.add_argument("--patch", action="store_true")
    stages.add_argument("--cyclic", action="store_true")
    stages.add_argument("--forecast-density", action="store_true")
    stages.add_argument("--canonical", action="store_true")
    stages.add_argument("--cyclic-fusion", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026/dev"
    candidates = (canonical_views() if args.canonical else forecast_density() if args.forecast_density else cyclic_models() if args.cyclic else patch_models() if args.patch
                  else transported() if args.transport else variants())
    if args.cyclic_fusion:
        name="Fusion-NA-BEATs-CyclicStereo-Density"
        spec=dict(members=["D5-final-cosine-15","E6-rdp4-k3-s75","Control-CyclicSpectrum-StereoLocalDensity"],
                  normalization="iqr",weights=[2,1,1])
        configs(args.report,[(name,dict(model="fusion",**spec))])
        fusions(root,[dict(name=name,**spec)])
    else:
        paths = configs(args.report, candidates)
        fits(root, paths, args.workers)
    save(args.report / "comparison.csv", report_rows(root, sorted(f.stem for f in (args.report / "configs").glob("*.toml"))))
    export_diagnostics(root,args.report)
