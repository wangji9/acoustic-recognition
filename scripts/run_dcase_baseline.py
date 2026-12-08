"""Verify the complete DCASE 2026 Task 2 release and run the official baseline."""

import argparse
import csv
import fcntl
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from fetch_datasets import entries, verify


PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT / "reference-repos/dcase-official-baseline"
WORK = PROJECT / "artifacts/dcase-baseline"
DATASET = "DCASE2026-Task2"
SPLITS = {19336329: "dev", 20151556: "additional_train", 20437238: "eval"}
EXPECTED_ARCHIVES = {"dev": 7, "additional_train": 5, "eval": 5}


def verified_layout(root):
    audio = root / DATASET / "audio"
    layout = {split: {} for split in EXPECTED_ARCHIVES}
    for directory, record, item in entries(root, DATASET):
        archive = directory / item["key"]
        if not archive.is_file() or not verify(archive, item):
            raise RuntimeError(f"Missing or invalid Zenodo archive: {archive}")
        split = SPLITS[record]
        unpacked = audio / split / archive.stem
        subdirs = [path for path in unpacked.iterdir()
                   if path.is_dir() and not path.name.startswith(".") and path.name != "__MACOSX"]
        if len(subdirs) != 1:
            raise RuntimeError(f"Expected one machine directory in {unpacked}: {subdirs}")
        machine, = subdirs
        if machine.name in layout[split]:
            raise RuntimeError(f"Duplicate {split} machine: {machine.name}")
        layout[split][machine.name] = machine

    for split, count in EXPECTED_ARCHIVES.items():
        if len(layout[split]) != count:
            raise RuntimeError(f"{split}: expected {count} archives, found {len(layout[split])}")
    return layout


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    target.symlink_to(source, target_is_directory=source.is_dir())


def prepare_inputs(layout):
    tasks = []
    for mode, split in (("dev", "dev"), ("eval", "additional_train")):
        config = BASELINE / "datasets" / f"machine_type_2026_{mode}.yaml"
        machines = yaml.safe_load(config.read_text())["DCASE2026T2"]["machine_type"]
        if machines.keys() != layout[split].keys():
            raise RuntimeError(f"{mode}: audio machine names differ from official baseline config")
        if mode == "eval" and machines.keys() != layout["eval"].keys():
            raise RuntimeError("Evaluation machines do not match the additional training split")
        for machine in machines:
            base = WORK / "data/dcase2026t2" / f"{mode}_data" / "raw" / machine
            test_split = "dev" if mode == "dev" else "eval"
            for name, path, expected in (
                ("train", layout[split][machine] / "train", 1000),
                ("test", layout[test_split][machine] / "test", 200),
            ):
                count = sum(1 for file in path.glob("*.wav") if file.is_file())
                if count != expected:
                    raise RuntimeError(f"{path}: expected {expected} WAVs, found {count}")
                link(path, base / name)
            tasks.append((mode, machine))
    return tasks


def validate_scores(run, mode, machine, score):
    directory = run / "results" / f"{mode}_data" / f"baseline_{score}"
    files = list(directory.glob(f"anomaly_score_DCASE2026T2{machine}_section_00_test_*.csv"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one {score} score CSV for {mode}/{machine}, got {files}")
    with files[0].open(newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 200 or len({row[0] for row in rows}) != 200:
        raise RuntimeError(f"Expected 200 unique scores in {files[0]}")
    if not all(len(row) == 2 and math.isfinite(float(row[1])) for row in rows):
        raise RuntimeError(f"Non-finite or invalid scores in {files[0]}")


def run_machine(task, run, epochs, env):
    mode, machine = task
    log = run / "machine-logs" / f"{mode}-{machine}.log"
    completed = log.with_suffix(".ok")
    if completed.is_file():
        for score in ("MSE", "MAHALA"):
            validate_scores(run, mode, machine, score)
        return
    print(f"START {mode}/{machine}", flush=True)
    base = [
        sys.executable, "-u", str(BASELINE / "train.py"),
        f"--{mode}", "--dataset", f"DCASE2026T2{machine}", "--mono", "False",
        "--dataset_directory", "../data", "--use_ids", "0", "-tag=id(0_)",
        "--epochs", str(epochs), "--use_cuda", "True",
    ]
    # The upstream entry point finishes training before scoring and reporting.
    # Reuse a finished model if a previous run failed in the reporting stage.
    trained = log.is_file() and "============ END OF TRAIN ============" in log.read_text()
    suffix = "_Eval" if mode == "eval" else ""
    name = f"DCASE2023T2-AE_DCASE2026T2{machine}_id(0_){suffix}_seed13711"
    checkpoint = run / "models/checkpoint/baseline" / name / "checkpoint.tar"
    restart = not trained and checkpoint.is_file()
    mse_phase = ["--test_only"] if trained else (["--restart"] if restart else [])
    if restart:
        print(f"RESUME {mode}/{machine}: restoring weights, Adam state and available RNG state", flush=True)
    with log.open("a" if trained or restart else "w") as stream:
        for score, phase in (("MSE", mse_phase), ("MAHALA", ["--test_only"])):
            subprocess.run(base + ["--score", score, *phase], cwd=run, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
            validate_scores(run, mode, machine, score)
    completed.touch()
    print(f"DONE {mode}/{machine}: 200 MSE and 200 MAHALA scores", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="Clear previous checkpoints and completion markers for this run")
    args = parser.parse_args()
    if args.epochs < 1 or args.jobs < 1:
        parser.error("--epochs and --jobs must be positive")
    root = Path(os.environ.get("ACOUSTIC_DATA_ROOT", "/mnt/disk_2T/wangji")).resolve()

    (PROJECT / "logs").mkdir(parents=True, exist_ok=True)
    with (PROJECT / "logs/DCASE2026-Task2.prepare.lock").open("a") as lock:
        print("Waiting for the dataset download and extraction to finish", flush=True)
        fcntl.flock(lock, fcntl.LOCK_SH)
        tasks = prepare_inputs(verified_layout(root))
    print("DATA READY: 17 verified ZIPs, 12,000 training WAVs, 2,400 test WAVs", flush=True)

    run = WORK / f"epochs-{args.epochs}"
    if args.force and run.exists():
        import shutil
        for sub in ("machine-logs", "logs", "models", "results", "visualizations"):
            shutil.rmtree(run / sub, ignore_errors=True)
        for f in ("summary.json", "summary-dev.csv", "summary-eval.csv",
                  "summary-dev-official.csv", "summary-eval-official.csv",
                  "summary-dev-official-percent.csv", "summary-eval-official-percent.csv"):
            (run / f).unlink(missing_ok=True)
    (run / "machine-logs").mkdir(parents=True, exist_ok=True)
    link(BASELINE / "baseline.yaml", run / "baseline.yaml")
    link(BASELINE / "datasets", run / "datasets")
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               MKL_NUM_THREADS="2", NUMBA_NUM_THREADS="2", TQDM_DISABLE="1")

    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(run_machine, task, run, args.epochs, env) for task in tasks]
            for future in futures:
                future.result()
    subprocess.run([sys.executable, str(PROJECT / "scripts/summarize_dcase_baseline.py"),
                    "--epochs", str(args.epochs)], cwd=PROJECT, env=env, check=True)
    subprocess.run([sys.executable, str(PROJECT / "scripts/visualize_dcase_training.py"),
                    "--epochs", str(args.epochs)], cwd=PROJECT, env=env, check=True)
    print(f"BASELINE READY: results in {run / 'results'}", flush=True)


if __name__ == "__main__":
    main()
