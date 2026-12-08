"""Download and verify the official Zenodo archives for the project."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


RECORDS = {
    "MIMII-DUE": (4740355,),
    "DCASE2026-Task2": (20437238, 19336329, 20151556),
    "MIMII": (3384388,),
    "ToyADMOS": (3351307,),
}
CURL = ["curl", "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "90"]


def entries(root, dataset):
    directory = root / dataset / "archives"
    directory.mkdir(parents=True, exist_ok=True)
    for record in RECORDS[dataset]:
        metadata = directory / f"zenodo-{record}.json"
        if not metadata.exists():
            pending = metadata.with_suffix(".json.tmp")
            subprocess.run(CURL + ["--retry", "3", "--max-time", "60", "--output",
                                   str(pending), f"https://zenodo.org/api/records/{record}"],
                           check=True)
            json.loads(pending.read_text(encoding="utf-8"))
            pending.replace(metadata)
        files = json.loads(metadata.read_text(encoding="utf-8"))["files"]
        for entry in sorted(files, key=lambda entry: entry["key"]):
            yield directory, record, entry


def verify(path, entry):
    if path.stat().st_size != entry["size"]:
        return False
    algorithm, expected = entry["checksum"].split(":", 1)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest() == expected


def download(task):
    directory, record, entry = task
    key = entry["key"]
    if Path(key).name != key or key in {"", ".", ".."}:
        raise ValueError(f"Invalid filename: {key!r}")
    final = directory / key
    partial = directory / f"{key}.part"
    if final.is_file():
        if verify(final, entry):
            return
        raise ValueError(f"Existing archive failed verification: {final}")

    url = f"https://zenodo.org/records/{record}/files/{quote(key)}?download=1"
    print(f"START {directory.parent.name}/{key} {entry['size']}", flush=True)
    for attempt in range(4):
        size = partial.stat().st_size if partial.exists() else 0
        if size < entry["size"]:
            # Distinguish cached responses for different requested ranges.
            source = f"{url}&resume={size}" if size else url
            command = CURL + ["--continue-at", "-", "--output", str(partial), source]
            subprocess.run(command)
        if partial.exists() and partial.stat().st_size >= entry["size"]:
            if verify(partial, entry):
                partial.replace(final)
                print(f"VERIFIED {directory.parent.name}/{key}", flush=True)
                return
            rejected = partial.with_suffix(f".bad-{time.time_ns()}")
            partial.replace(rejected)
            print(f"CHECKSUM ERROR {rejected}", flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Download incomplete: {partial}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=RECORDS, default=list(RECORDS))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    tasks = [task for dataset in args.datasets for task in entries(args.root, dataset)]
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download, task) for task in tasks]
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                failures.append(exc)
                print(f"ERROR {exc}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} file(s) failed")


if __name__ == "__main__":
    main()
