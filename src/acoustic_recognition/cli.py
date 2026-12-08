"""Read and describe the first available WAV from a configured dataset."""

import argparse
import json
import os
from pathlib import Path

from .datasets import dataset_dir, iter_wavs, read_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Dataset key from the TOML configuration")
    parser.add_argument("--config", type=Path,
                        default=Path(os.environ.get("ACOUSTIC_DATA_CONFIG", "configs/datasets.toml")))
    parser.add_argument("--file", type=Path, help="WAV path relative to the dataset's audio directory")
    args = parser.parse_args()

    try:
        directory = dataset_dir(args.config, args.dataset).resolve()
        if args.file:
            path = (directory / args.file).resolve()
            if not path.is_relative_to(directory):
                parser.error("--file must point inside the dataset")
        else:
            path = next(iter_wavs(directory), None)
        if path is None:
            parser.exit(1, f"No extracted WAV files in {directory}. Check the dataset preparation logs.\n")
        sample_rate, samples = read_audio(path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    frames, channels = samples.shape
    print(json.dumps({
        "dataset": args.dataset,
        "path": str(path),
        "sample_rate": sample_rate,
        "frames": frames,
        "channels": channels,
        "dtype": str(samples.dtype),
        "seconds": frames / sample_rate,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
