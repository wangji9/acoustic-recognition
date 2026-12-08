"""Fit matched DCASE models, select score fusions on Dev, and evaluate the frozen choices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from acoustic_recognition.fusion import run_fusion
from diagnose_frequency_fusion import BASELINE
from six_direction_study import SEEDS, completed, select


ANCHOR = "D5-final-cosine-15"
FREQUENCY = "E6-rdp4-k3-s75"
PREFIX = "NA-BEATs-DomainContrastive-FrequencyKNN"
PLAN = Path("configs/studies/dcase2026-frequency-refinement.toml")


def load_models(report, followup=False):
    with PLAN.open("rb") as stream:
        plan = tomllib.load(stream)
    directory = report / "configs"
    directory.mkdir(exist_ok=True)
    families, configs = {}, {}
    for view, group in (("frequency", plan["frequency_models"]), ("trajectory", plan["trajectory_models"])):
        for entry in group:
            values = {**plan[view], **entry}
            if values.pop("followup", False) != followup:
                continue
            name = values["experiment"]
            families.setdefault(values.pop("family", view), []).append(name)
            path = directory / (name + ".toml")
            path.write_text("".join(f"{key} = {json.dumps(value)}\n" for key, value in values.items()), encoding="utf-8")
            configs[name] = path
    return families, configs


def fit_jobs(root, configs, workers):
    existing = completed(root)
    jobs = [(name, seed) for seed in SEEDS for name in configs if seed not in existing.get(name, {})]

    def run(job):
        name, seed = job
        subprocess.run([sys.executable, "-u", "-m", "acoustic_recognition.experiment", "run", str(configs[name]),
                        "--split", root.name, "--seed", str(seed)], check=True)

    # Warm the shared waveform cache once for each split before dispatching all waveform consumers.
    prime = ("HarmonicTrajectory-Coherent-PatchMemory", SEEDS[0])
    frequency = [job for job in jobs if job[0].startswith("NA-BEATs-")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queued = [pool.submit(run, job) for job in frequency]
        if prime in jobs:
            run(prime)
        list(pool.map(run, (job for job in jobs if job != prime and job not in frequency)))
        for future in queued:
            future.result()


def fusion_candidates(trials, families):
    candidates = []

    def add(suffix, members, weights, method="equal", influence=1.0, normalization="iqr"):
        candidates.append({"name": f"{PREFIX}-{suffix}", "members": members, "weights": weights,
                           "method": method, "influence": influence, "normalization": normalization})

    for primary in (1, 4, 8):
        add(f"Weight{primary}-1", [ANCHOR, FREQUENCY], [primary, 1])
    add("Quantile", [ANCHOR, FREQUENCY], [2, 1], normalization="quantile")
    for cap in (0.5, 1.0, 2.0):
        add(f"Bounded{cap:g}", [ANCHOR, FREQUENCY], [2, 1], "bounded", cap)
    add("PositiveBounded", [ANCHOR, FREQUENCY], [2, 1], "positive")
    for suffix, branch in zip(("BalancedK1", "BalancedK2", "BalancedShrink"), families["frequency"], strict=True):
        add(suffix, [ANCHOR, branch], [2, 1])
        add(suffix + "-Bounded", [ANCHOR, branch], [2, 1], "bounded")
    for family, entries in families.items():
        if family != "frequency":
            name = select(trials, tuple(entries))
            add(f"Plus-{name}", [ANCHOR, FREQUENCY, name], [4, 2, 1])
    return candidates


def fit_fusions(root, candidates):
    existing = completed(root)
    for item in candidates:
        for seed in SEEDS:
            if seed not in existing.get(item["name"], {}):
                run_fusion(split=root.name, seed=seed, **item)


def lock(dev, report, families):
    trials = completed(dev)
    candidates = fusion_candidates(trials, families)
    fit_fusions(dev, candidates)
    trials = completed(dev)
    groups = {
        "bounded/weight": [r["name"] for r in candidates if r["members"] == [ANCHOR, FREQUENCY]],
        "balanced": [r["name"] for r in candidates if r["members"][-1] in families["frequency"]],
        "harmonic": [r["name"] for r in candidates if len(r["members"]) == 3],
    }
    winners = {kind: select(trials, tuple(names)) for kind, names in groups.items()}
    keep = [r for r in candidates if r["name"] in winners.values()]
    plan = {"seeds": SEEDS, "reference_methods": [BASELINE, ANCHOR, FREQUENCY],
            "models": families, "dev_fusions": candidates, "eval_fusions": keep, "selection": winners}
    (report / "frozen-eval.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(winners, indent=2), flush=True)


def followup(root, report, families, configs, workers):
    fit_jobs(root / "dev", configs, workers)
    candidates = []
    for branch in families["frequency"]:
        suffix = branch.rsplit("-", 1)[-1]
        for method in ("equal", "bounded"):
            candidates.append({"name": f"{PREFIX}-{suffix}-{method}", "members": [ANCHOR, branch],
                               "weights": [2, 1], "method": method, "normalization": "iqr"})
    extended = {"name": f"{PREFIX}-Plus-HarmonicAE480", "members": [ANCHOR, FREQUENCY, families["autoencoder"][0]],
                "weights": [4, 2, 1], "method": "equal", "normalization": "iqr"}
    fit_fusions(root / "dev", [*candidates, extended])
    trials = completed(root / "dev")
    winner = select(trials, tuple(item["name"] for item in candidates))
    eligible = [item for item in candidates if item["name"] == winner]
    plan = {"models": families, "dev_fusions": [*candidates, extended], "eval_fusions": [*eligible, extended],
            "selection": {"spectral_common_mode": winner, "extended_autoencoder": extended["name"]}}
    (report / "followup-frozen-eval.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan["selection"], indent=2), flush=True)
    fit_jobs(root / "eval", configs, workers)
    fit_fusions(root / "eval", plan["eval_fusions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("stage", choices=("dev", "lock", "eval", "all", "followup"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026"
    families, configs = load_models(args.report, followup=args.stage == "followup")
    if args.stage == "followup":
        followup(root, args.report, families, configs, args.workers)
        return
    if args.stage in ("dev", "all"):
        fit_jobs(root / "dev", configs, args.workers)
    if args.stage in ("lock", "all"):
        lock(root / "dev", args.report, families)
    if args.stage in ("eval", "all"):
        plan = json.loads((args.report / "frozen-eval.json").read_text(encoding="utf-8"))
        fit_jobs(root / "eval", configs, args.workers)
        fit_fusions(root / "eval", plan["eval_fusions"])


if __name__ == "__main__":
    main()
