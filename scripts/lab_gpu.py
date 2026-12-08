"""Record board-level GPU telemetry every three seconds."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import sleep


FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu")


def sample():
    result = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=5)
    for index, name, util, used, total, power, temp in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        yield {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "gpu": int(index), "name": name, "util": float(util), "used": float(used),
               "total": float(total), "power": float(power), "temp": float(temp)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            for row in sample():
                file = args.directory / (row["time"][:10] + ".jsonl")
                with file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(exc, flush=True)
        sleep(3)


if __name__ == "__main__":
    main()
