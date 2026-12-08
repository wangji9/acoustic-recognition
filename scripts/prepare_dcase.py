"""Download and unpack the official DCASE Task 2 archives."""

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]


def prepare(url, destination):
    name = url.rsplit("/", 1)[-1]
    archive = destination / "archives" / name
    if name.startswith("dev_"):
        split = "dev"
    else:
        split = "additional_train" if name.endswith("_train.zip") else "eval"
    extracted = destination / "audio" / split / archive.stem
    ready = extracted / ".ready"
    if ready.exists():
        return
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        download_url = f"{url}?download=1"
        if partial.exists():
            download_url += f"&resume={partial.stat().st_size}"
        print(f"Downloading {name}", flush=True)
        subprocess.run(["curl", "-fLsS", "--connect-timeout", "25", "--speed-limit", "1024",
                        "--speed-time", "90", "--retry", "4", "--retry-all-errors",
                        "-C", "-", "-o", str(partial), download_url], check=True)
        partial.replace(archive)
    print(f"Extracting {name}", flush=True)
    with ZipFile(archive) as source:
        source.extractall(extracted)
    ready.touch()
    print(f"Ready {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", choices=("2025", "2026"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    base = args.root / f"DCASE{args.year}-Task2"
    (base / "archives").mkdir(parents=True, exist_ok=True)
    source = PROJECT / f"reference-repos/dcase-official-baseline/datasets/download_path_{args.year}.yaml"
    urls = re.findall(r"https://\S+\.zip", source.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for _ in pool.map(lambda url: prepare(url, base), urls):
            pass


if __name__ == "__main__":
    main()
