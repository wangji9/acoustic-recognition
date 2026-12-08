"""Calibrate multi-scale Dev scores and freeze the numbered Eval study."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
import tomllib


SEEDS = (42, 13711, 2026)
PREFIXES = ("E1", "E2", "E3", "E4", "E5", "E6", "D1", "D2", "D3", "D4", "D5")
DIRECTIONS = {
    "D1": ("D1-", "E2-beats-knn-k5", "E2-beats-knn-k1", "logmel-knn-near", "eat-knn", "m2d-knn", "clap-knn"),
    "D2": ("D2-gate-final-", "D2-spectral-subtraction", "D2-spectral-subtraction-k1", "D2-wiener",
           "D2-wiener-k1", "D2-beamforming", "D2-beamforming-k1", "E4-", "E5-"),
    "D3": ("D3-", "E1-", "E2-", "E3-"),
    "D4": ("D4-", "E6-", "na-beats-patch-bank-level"),
    "D5": ("D5-final-", "na-beats-condition-adapter-es100", "na-beats-masked-context-es100"),
    "D6": ("E7-",),
}


def completed(root):
    methods = {}
    for path in sorted(root.glob("*/summary.json"), reverse=True):
        info = json.loads(path.with_name("run.json").read_text(encoding="utf-8"))
        if info["status"] != "complete":
            continue
        seed = info["seed"]
        methods.setdefault(info["experiment"], {}).setdefault(seed, (path.parent, json.loads(path.read_text())))
    return methods


def select(methods, patterns):
    eligible = [name for name, trials in methods.items() if all(seed in trials for seed in SEEDS)
                and any(name.startswith(pattern) if pattern.endswith("-") else name == pattern
                        for pattern in patterns)]
    if not eligible:
        raise RuntimeError(f"No three-seed Dev results for {patterns}")
    return max(eligible, key=lambda name: (mean(methods[name][seed][1]["omega"] for seed in SEEDS),
                                          mean(methods[name][seed][1]["pauc"] for seed in SEEDS), name))


def ensure_validation(methods, method, seed):
    trial = methods[method][seed][0]
    if not (trial / "validation_scores.csv").is_file():
        subprocess.run([sys.executable, "-u", "-m", "acoustic_recognition.experiment", "run",
                        f"configs/experiments/dcase2026-{method}.toml", "--split", "dev", "--seed", str(seed)],
                       check=True)


def run_fusion_grid(root, report):
    methods = completed(root)
    global_name = select(methods, ("E5-",))
    segment = select(methods, ("D4-segment-",))
    frequency = select(methods, ("E6-",))
    three = [global_name, segment, frequency]
    patch = "na-beats-patch-bank-level"
    four = [*three, patch]
    teacher = "na-beats-rdp4-teacher1"
    grid = [
        {"name": "D6-global-frequency-z", "members": [global_name, frequency], "normalization": "zscore"},
        *[{"name": f"E7-multiscale-{norm}", "members": three, "normalization": norm}
          for norm in ("p95", "zscore", "iqr", "quantile")],
        *[{"name": f"E7-multiscale-{norm}-frequency", "members": three, "normalization": norm, "weights": [0.5, 1, 4]}
          for norm in ("zscore", "iqr", "quantile")],
        *[{"name": f"E7-multiscale-{norm}-patch", "members": four, "normalization": norm, "weights": [0.5, 1, 4, 0.5]}
          for norm in ("zscore", "quantile")],
        {"name": "E7-multiscale-zscore-strong-frequency", "members": three, "normalization": "zscore",
         "weights": [0.25, 0.5, 6]},
        *[{"name": f"E7-multiscale-{norm}-extra-checkpoint", "members": [*three, teacher],
           "normalization": norm, "weights": [0.5, 1, 4, 4]}
          for norm in ("zscore", "iqr", "quantile")],
    ]
    output = report / "fusion-grid.json"
    output.write_text(json.dumps(grid, indent=2) + "\n")
    for seed in SEEDS:
        for member in (*four, teacher):
            ensure_validation(methods, member, seed)
        for candidate in grid:
            if seed in methods.get(candidate["name"], {}):
                continue
            command = [sys.executable, "-u", "-m", "acoustic_recognition.fusion", candidate["name"],
                       *candidate["members"], "--split", "dev", "--seed", str(seed),
                       "--normalization", candidate["normalization"]]
            if "weights" in candidate:
                command.extend(["--weights", *map(str, candidate["weights"])])
            subprocess.run(command, check=True)


def required_methods(report):
    required = set()
    for prefix in PREFIXES:
        for path in Path("configs/experiments").glob(f"dcase2026-{prefix}-*.toml"):
            required.add(tomllib.loads(path.read_text())["experiment"])
    fusion_grid = json.loads((report / "fusion-grid.json").read_text())
    required.update(candidate["name"] for candidate in fusion_grid)
    return sorted(required), fusion_grid


def write_study(path, groups, fusion=None):
    lines = [f"seeds = {list(SEEDS)}"]
    if fusion is None:
        lines.append("fusion = []")
    lines.extend(["", "[eval]", f"groups = {json.dumps(groups)}"])
    candidates = (fusion,) if isinstance(fusion, dict) else fusion or ()
    for candidate in candidates:
        lines.extend(["", "[[fusion]]", f'name = {json.dumps(candidate["name"])}', 'method = "equal"',
                      f'members = {json.dumps(candidate["members"])}',
                      f'normalization = {json.dumps(candidate["normalization"])}'])
        if "weights" in candidate:
            lines.append(f'weights = {json.dumps(candidate["weights"])}')
    path.write_text("\n".join(lines) + "\n")


def freeze(root, report, wait=False):
    required, fusion_grid = required_methods(report)
    previous = None
    while True:
        methods = completed(root)
        missing = [method for method in required if any(seed not in methods.get(method, {}) for seed in SEEDS)]
        if not missing:
            break
        if not wait:
            raise RuntimeError(f"Still missing Dev runs for {', '.join(missing)}")
        if previous != missing:
            print(f"Awaiting Dev runs for {', '.join(missing)}", flush=True)
        previous = missing
        time.sleep(25)

    numbered = {"E0": "Official AE / MSE"}
    numbered.update({f"E{i}": select(methods, (f"E{i}-",)) for i in range(1, 8)})
    base = report / "selected-base.json"
    if base.is_file() and any(numbered[label] != method for label, method in json.loads(base.read_text()).items()):
        raise RuntimeError("The numbered selection differs from the base Eval lock")
    locked_fusion = report / "selected-fusion.json"
    if locked_fusion.is_file() and numbered["E7"] != json.loads(locked_fusion.read_text())["name"]:
        raise RuntimeError("The selected fusion differs from the existing Eval lock")
    directions = {label: select(methods, patterns) for label, patterns in DIRECTIONS.items()}
    fusion = next(candidate for candidate in fusion_grid if candidate["name"] == numbered["E7"])
    controls = ["na-beats-condition-adapter-es100", "na-beats-masked-context-es100",
                select(methods, ("D5-final-",)), select(methods, ("D2-gate-final-",)),
                select(methods, ("D2-spectral-subtraction", "D2-wiener", "D2-beamforming",
                                 "D2-spectral-subtraction-k1", "D2-wiener-k1", "D2-beamforming-k1")),
                select(methods, ("D3-",))]
    selected = dict.fromkeys([*(numbered[f"E{i}"] for i in range(1, 7)), *directions.values(),
                              *fusion["members"], *controls])
    selected.pop(numbered["E7"])
    groups = [[], [], []]
    for method in selected:
        with Path(f"configs/experiments/dcase2026-{method}.toml").open("rb") as stream:
            feature = tomllib.load(stream).get("feature", "logmel")
        group = (0 if feature in ("beats", "beats_layers", "beats_enhanced") else
                 1 if feature.startswith("dcase2026_na") else 2)
        groups[group].append(method)
    active = [group for group in groups if group]
    write_study(report / "frozen-eval.toml", active, fusion)
    for name, values in (("selected-numbered", numbered), ("direction-winners", directions)):
        (report / f"{name}.json").write_text(json.dumps(values, indent=2) + "\n")
    print(json.dumps({"numbered": numbered, "directions": directions}, indent=2))


def freeze_base(root, report):
    methods = completed(root)
    ids = ("E1", "E2", "E3", "E5", "E6")
    numbers = {number: select(methods, (number + "-",)) for number in ids}
    write_study(report / "frozen-eval-base.toml", [list(numbers.values())])
    (report / "selected-base.json").write_text(json.dumps(numbers, indent=2) + "\n")
    print(json.dumps(numbers, indent=2))


def freeze_fusion(root, report):
    methods = completed(root)
    fusion_grid = json.loads((report / "fusion-grid.json").read_text())
    for candidate in fusion_grid:
        if any(seed not in methods.get(candidate["name"], {}) for seed in SEEDS):
            raise RuntimeError(f'Awaiting the full Dev grid for {candidate["name"]}')
    name = select(methods, ("E7-",))
    selected = next(candidate for candidate in fusion_grid if candidate["name"] == name)
    write_study(report / "frozen-eval-fusion.toml", [selected["members"]], selected)
    (report / "selected-fusion.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fusion", "freeze", "freeze-base", "freeze-fusion"))
    parser.add_argument("report", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026" / "dev"
    if args.stage == "fusion":
        run_fusion_grid(root, args.report)
    elif args.stage == "freeze":
        freeze(root, args.report, args.wait)
    elif args.stage == "freeze-base":
        freeze_base(root, args.report)
    else:
        freeze_fusion(root, args.report)


if __name__ == "__main__":
    main()
