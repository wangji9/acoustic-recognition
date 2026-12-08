"""Use Dev curves to refine each paradigm and extend runs still improving at their budget limit."""

import argparse
import json
import os
from pathlib import Path
import time
import tomllib

from five_paradigm_study import configs, fits, fusions
from report_six_directions import trainings
from six_direction_study import SEEDS, completed, select


def save_config(report, values):
    path = report / "configs" / (values["experiment"] + ".toml")
    path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items()))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    families, original = configs(args.report)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    while True:
        trials = completed(root / "dev")
        if all(all(s in trials.get(n, {}) for s in SEEDS) for n in original):
            break
        time.sleep(15)
    changes = {
        "P1": {"adapter_width": 192, "learning_rate": 0.0005},
        "P2": {"state_dimensions": 32, "learning_rate": 0.0005},
        "P3": {"strategy": "student", "epochs": 240, "semantic_weight": 0.0005},
        "P4": {"strategy": "utility", "far_utility": 1.0},
        "P5": {"strategy": "intervention", "invariance_weight": 0.3},
    }
    paths, proposals = {}, {}
    for family, names in families.items():
        winner = select(trials, tuple(names))
        settings = tomllib.loads(original[winner].read_text())
        settings.update(changes[family], experiment=f"{family}-DevRefinement")
        path = save_config(args.report, settings)
        paths[settings["experiment"]] = path
        proposals[family] = {"parent": winner, "candidate": settings["experiment"], "changes": changes[family]}
    (args.report / "refinement-design.json").write_text(json.dumps(proposals, indent=2) + "\n")
    fits(root / "dev", paths, args.workers)
    # A long run is justified by a material loss improvement in its last ten epochs.
    trials = completed(root / "dev")
    extended = {}
    for name, path in paths.items():
        curves = [row for seed in SEEDS for row in trainings(trials[name][seed][0])]
        if any(float(row["last_ten_relative_improvement"]) > 0.002 and row["stop_reason"] == "epoch_limit" for row in curves):
            values = tomllib.loads(path.read_text())
            values.update(experiment=name + "-Long480", epochs=480, early_stop_patience=36)
            extended[values["experiment"]] = save_config(args.report, values)
    fits(root / "dev", extended, args.workers)
    trials = completed(root / "dev")
    final = {}
    for family, names in families.items():
        extra = [n for n in (*paths, *extended) if n.startswith(family)]
        final[family] = select(trials, tuple([*names, *extra]))
    candidates = [{"name": f"{family}-Refined-NA-BEATs-Fusion", "members": ["D5-final-cosine-15", "E6-rdp4-k3-s75", name],
                   "weights": [4, 2, 0.25], "normalization": "iqr"} for family, name in final.items()]
    fusions(root / "dev", candidates)
    plan = {"models": list(paths) + list(extended), "selected": final, "dev_fusions": candidates, "eval_fusions": candidates,
            "stop_rule": "Original and refined configurations completed, plus 480-epoch extension for material tail improvements."}
    (args.report / "refinement-frozen-eval.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)
    needed = {name: original[name] for name in final.values() if name in original}
    fits(root / "eval", {**needed, **paths, **extended}, args.workers)
    fusions(root / "eval", candidates)


if __name__ == "__main__":
    main()
