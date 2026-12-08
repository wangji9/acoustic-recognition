"""Execute the frozen DCASE study on Eval, reusing completed runs by name and seed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    with args.study.open("rb") as stream:
        study = tomllib.load(stream)
    root = Path(os.environ["ACOUSTIC_RUN_ROOT"]) / "dcase2026" / "eval"
    raw_references = {member for item in study["fusion"] if item.get("normalization", "p95") != "p95"
                      for member in item["members"]}

    def run(name, seed, command):
        for path in root.glob(f"*_{name}_s{seed}/run.json"):
            info = json.loads(path.read_text(encoding="utf-8"))
            if (info["experiment"] == name and info["status"] == "complete"
                    and (name not in raw_references or path.with_name("validation_scores.csv").is_file())):
                print("Reuse", path.parent.name, flush=True)
                return
        subprocess.run([sys.executable, "-u", "-m", *command, "--split", "eval", "--seed", str(seed)],
                       check=True)

    def group(methods):
        for name in methods:
            for seed in study["seeds"]:
                run(name, seed, ["acoustic_recognition.experiment", "run",
                                 f"configs/experiments/dcase2026-{name}.toml"])

    with ThreadPoolExecutor(max_workers=len(study["eval"]["groups"])) as pool:
        for _ in pool.map(group, study["eval"]["groups"]):
            pass
    for candidate in study["fusion"]:
        calibration = ["--normalization", candidate.get("normalization", "p95")]
        if "weights" in candidate:
            calibration.extend(["--weights", *map(str, candidate["weights"])])
        for seed in study["seeds"]:
            run(candidate["name"], seed, ["acoustic_recognition.fusion", candidate["name"],
                                          *candidate["members"], "--method", candidate["method"], *calibration])


if __name__ == "__main__":
    main()
