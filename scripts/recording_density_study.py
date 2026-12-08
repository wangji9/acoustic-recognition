"""Matched encoder and cross-frequency ablations for normal recording density."""

import argparse
import json
import os
from pathlib import Path

from five_paradigm_study import fits
from six_direction_study import completed, select


def configurations(report, refinement, conditions=False):
    shared = dict(dataset="dcase2026", model="recording_density", channels="near", components=16,
                  epochs=240, learning_rate=0.04, early_stop_min_epochs=40,
                  early_stop_patience=25, early_stop_relative_delta=0.0001, joint=True)
    backbones = {"BEATs": "beats", "NA-BEATs": "dcase2026_nabeats_seed0", "NA-EAT": "dcase2026_naeat_seed0",
                 "NA-DaSheng": "dcase2026_nadasheng_seed0"}
    trials = {f"{name}-Global-KernelDensity16": dict(feature=feature) for name, feature in backbones.items()}
    for joint in (False, True):
        mode = "Joint" if joint else "Independent"
        trials[f"NA-BEATs-RDP4-{mode}Density16"] = dict(feature="dcase2026_nabeats_seed0_grid",
                                                        channels="bands_rdp4", joint=joint)
    if refinement:
        for rank, shift in ((16, True), (64, False), (64, True)):
            label = "DomainShift" if shift else ""
            trials[f"NA-BEATs-RDP4-{label}JointDensity{rank}"] = dict(feature="dcase2026_nabeats_seed0_grid",
                channels="bands_rdp4", domain_shift=shift, components=rank)
        trials["NA-DaSheng-DomainShift-KernelDensity16"] = dict(feature=backbones["NA-DaSheng"], domain_shift=True)
    if conditions:
        trials = {f"NA-BEATs-StateGaussian-{mode}": dict(model="operating_state", condition_labels=mode,
                  epochs=0, feature="dcase2026_nabeats_seed0_grid", channels="bands_rdp4", components=64)
                  for mode in ("hidden", "shuffled", "observed")}
    directory = report / "configs"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, values in trials.items():
        config = shared.copy()
        config.update(values, experiment=name)
        paths[name] = directory / (name + ".toml")
        paths[name].write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in config.items()))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--conditions", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    paths = configurations(args.report, args.refine, args.conditions)
    fits(root / "dev", paths, args.workers)
    if args.refine or args.conditions:
        selected = select(completed(root / "dev"), tuple(paths))
        filename = "conditions-frozen-eval.json" if args.conditions else "frozen-eval.json"
        (args.report / filename).write_text(json.dumps(dict(selected=selected, methods=list(paths)), indent=2))
        fits(root / "eval", paths, args.workers)
