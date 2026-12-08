"""Choose latent temporal controls on Dev and lock their independent evaluation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from six_direction_study import SEEDS, completed, ensure_validation, select, write_study


PROTOTYPES = ("BEATs-Windows-Prototype", "EAT-Windows-Prototype", "M2D-Windows-Prototype",
              "FISHER-Windows-Prototype", "CLAP-TimePatch-Prototype")
AR = ("BEATs-CausalTransformer-AR", "BEATs-NearFar-CausalTransformer-AR", "M2D-CausalTransformer-AR")
SSL = ("EAT-MaskedWindow-SSL", "EAT-MaskedWindow-NoPosition-SSL")
STATES = ("FISHER-GaussianStates-Markov-0", "FISHER-GaussianStates-Markov-35", "FISHER-GaussianStates-Markov-100")
M2D_DIFFUSION = ("M2D-Windows-LatentDDPM", "M2D-Windows-MaskedLatentDDPM")
CLAP_DIFFUSION = ("CLAP-TimePatch-LatentDDPM", "CLAP-TimePatch-MaskedLatentDDPM")
BASE = (*PROTOTYPES, *AR, *SSL, *STATES, *M2D_DIFFUSION, *CLAP_DIFFUSION)


def wait_for_dev(root, names, wait):
    last = []
    while True:
        trials = completed(root)
        pending = [name for name in names if any(seed not in trials.get(name, {}) for seed in SEEDS)]
        if not pending:
            return trials
        if not wait:
            raise RuntimeError(f"Missing Dev trials: {', '.join(pending)}")
        if last != pending:
            print("Awaiting Dev:", ", ".join(pending), flush=True)
        last = pending
        time.sleep(20)


def fusion_grid(trials, d5, e6):
    challengers = [select(trials, candidates) for candidates in (AR, SSL, STATES, M2D_DIFFUSION, CLAP_DIFFUSION)]
    pairs = [
        ("NA-BEATs-DomainContrastive-FrequencyKNN", [d5, e6], [2, 1]),
        *[(f"NA-BEATs-DomainContrastive-Plus-{name}", [d5, name], [5, 1]) for name in challengers],
    ]
    return [{"name": label, "members": members, "weights": weights, "normalization": "iqr"}
            for label, members, weights in pairs]


def dev_fusion(root, trials, candidates):
    for seed in SEEDS:
        for member in sorted({name for item in candidates for name in item["members"]}):
            ensure_validation(trials, member, seed)
        for item in candidates:
            if seed in trials.get(item["name"], {}):
                continue
            subprocess.run([sys.executable, "-u", "-m", "acoustic_recognition.fusion", item["name"],
                            *item["members"], "--split", "dev", "--seed", str(seed),
                            "--normalization", item["normalization"], "--weights", *map(str, item["weights"])],
                           check=True)
    return completed(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--six-directions", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026" / "dev"
    trials = wait_for_dev(root, BASE, args.wait)
    d5 = json.loads((args.six_directions / "direction-winners.json").read_text())["D5"]
    e6 = json.loads((args.six_directions / "selected-numbered.json").read_text())["E6"]
    candidates = fusion_grid(trials, d5, e6)
    names = tuple(item["name"] for item in candidates)
    trials = dev_fusion(root, trials, candidates)
    selected = {names[0], select(trials, names[1:])}
    final = [item for item in candidates if item["name"] in selected]
    m2d = select(trials, M2D_DIFFUSION)
    clap = select(trials, CLAP_DIFFUSION)
    groups = [
        [PROTOTYPES[0], *AR[:2]],
        [PROTOTYPES[1], *SSL, PROTOTYPES[3], STATES[0], select(trials, STATES)],
        [PROTOTYPES[2], AR[2], m2d, PROTOTYPES[4], clap, d5, e6],
    ]
    groups = [list(dict.fromkeys(group)) for group in groups]
    write_study(args.output / "frozen-eval.toml", groups, final)
    (args.output / "dev-fusion-grid.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (args.output / "eval-selections.json").write_text(json.dumps({"groups": groups, "fusion": final}, indent=2) + "\n")
    print(json.dumps({"groups": groups, "fusion": final}, indent=2))


if __name__ == "__main__":
    main()
