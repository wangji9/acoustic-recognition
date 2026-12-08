"""Locate published dataset files and read WAV audio at its original sample rate."""

import os
import tomllib
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def dataset_dir(config: Path, name: str) -> Path:
    with config.open("rb") as stream:
        settings = tomllib.load(stream)
    try:
        relative = settings["datasets"][name]
    except KeyError:
        choices = ", ".join(settings["datasets"])
        raise ValueError(f"Unknown dataset {name!r}. Available datasets: {choices}") from None
    root = Path(os.environ.get("ACOUSTIC_DATA_ROOT", settings["root"])).expanduser()
    return root / relative


def iter_wavs(directory: Path):
    """Yield extracted WAV paths. Hidden directories contain staging files."""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    for path, folders, files in os.walk(directory):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        for name in sorted(files):
            if name.lower().endswith(".wav"):
                yield Path(path) / name


def read_audio(path: Path) -> tuple[int, np.ndarray]:
    """Return sample rate and native PCM values shaped (frames, channels)."""
    sample_rate, samples = wavfile.read(path)
    if samples.ndim == 1:
        samples = samples[:, None]
    return sample_rate, samples
