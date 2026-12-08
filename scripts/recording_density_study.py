"""Matched encoder and cross-frequency ablations for normal recording density."""

import argparse
import json
import os
from pathlib import Path
import tomllib

from five_paradigm_study import fits, fusions
from six_direction_study import completed, select


def configurations(report, refinement, conditions=False, transfer=False):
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
    if transfer:
        shared = tomllib.loads(Path("configs/experiments/dcase2026-D5-final-cosine-15.toml").read_text())
        trials = {f"NA-BEATs-DomainContrastive-Attributes-{mode}": dict(condition_labels=mode, attribute_weight=0.2,
                  note="Train-only operating-condition auxiliary head on the D5 adapter.")
                  for mode in ("observed", "shuffled")}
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
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    paths = configurations(args.report, args.refine, args.conditions, args.transfer)
    fits(root / "dev", paths, args.workers)
    if args.refine or args.conditions or args.transfer:
        selected = select(completed(root / "dev"), tuple(paths))
        filename = "conditions-frozen-eval.json" if args.conditions else "frozen-eval.json"
        paired = []
        if args.transfer:
            filename = "transfer-frozen-eval.json"
            paired = [dict(name=name + "-FrequencyKNN", members=[name, "E6-rdp4-k3-s75"], weights=[2, 1],
                           normalization="iqr") for name in paths]
            fusions(root / "dev", paired)
        methods = [*paths, *(p["name"] for p in paired)]
        (args.report / filename).write_text(json.dumps(dict(selected=selected, methods=methods), indent=2))
        fits(root / "eval", paths, args.workers)
        fusions(root / "eval", paired)
