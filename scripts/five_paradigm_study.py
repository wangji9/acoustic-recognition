"""Run base and optimized state paradigms with Dev selection and locked Eval."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from acoustic_recognition.fusion import run_fusion
from six_direction_study import SEEDS, completed, select


REFERENCE = "NA-BEATs-DomainContrastive-FrequencyKNN-BalancedK1"


def configs(report):
    plan = tomllib.loads(Path("configs/studies/dcase2026-five-paradigms.toml").read_text())
    groups, paths = {}, {}
    target = report / "configs"
    target.mkdir(parents=True, exist_ok=True)
    for item in plan["models"]:
        values = {**plan["shared"], **item}
        family = values.pop("family")
        name = values["experiment"]
        groups.setdefault(family, []).append(name)
        path = target / (name + ".toml")
        path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in values.items()))
        paths[name] = path
    return groups, paths


def fits(root, paths, workers, device="cuda"):
    trials = completed(root)

    def job(pair):
        name, seed = pair
        if seed in trials.get(name, {}):
            return
        subprocess.run([sys.executable, "-u", "-m", "acoustic_recognition.experiment", "run", str(paths[name]),
                        "--split", root.name, "--seed", str(seed), "--device", device], check=True)

    prime = ("P5-BEATs-StateEnvironment-Base", SEEDS[0])
    jobs = [(n, s) for n in paths for s in SEEDS if (n, s) != prime]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = pool.submit(job, prime) if prime[0] in paths else None
        initial = [pair for pair in jobs if not pair[0].startswith("P5")]
        list(pool.map(job, initial))
        if running is not None:
            running.result()
        list(pool.map(job, [pair for pair in jobs if pair not in initial]))


def fusions(root, rows):
    trials = completed(root)
    for item in rows:
        for seed in SEEDS:
            if seed not in trials.get(item["name"], {}):
                run_fusion(split=root.name, seed=seed, **item)


def lock(root, report, families):
    scores = completed(root)
    chosen = {family: select(scores, tuple(names[1:])) for family, names in families.items()}
    candidates = [{"name": f"{family}-NA-BEATs-Plus-{name}-W{weight}", "members": ["D5-final-cosine-15", "E6-rdp4-k3-s75", name],
                   "weights": [4, 2, weight], "normalization": "iqr"}
                  for family, name in chosen.items() for weight in (0.25, 1.0)]
    fusions(root, candidates)
    scores = completed(root)
    selected = {family: select(scores, tuple(c["name"] for c in candidates if c["name"].startswith(family)))
                for family in families}
    frozen = {"seeds": SEEDS, "models": families, "selected_model": chosen, "selected_fusion": selected,
              "references": [REFERENCE, "D5-final-cosine-15", "E6-rdp4-k3-s75"],
              "dev_fusions": candidates, "eval_fusions": [c for c in candidates if c["name"] in selected.values()]}
    (report / "frozen-eval.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps({"models": chosen, "fusions": selected}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("stage", choices=("dev", "lock", "eval", "all"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    families, paths = configs(args.report)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    if args.stage in ("dev", "all"):
        fits(root / "dev", paths, args.workers)
    if args.stage in ("lock", "all"):
        lock(root / "dev", args.report, families)
    if args.stage in ("eval", "all"):
        plan = json.loads((args.report / "frozen-eval.json").read_text())
        fits(root / "eval", paths, args.workers)
        fusions(root / "eval", plan["eval_fusions"])


if __name__ == "__main__":
    main()
