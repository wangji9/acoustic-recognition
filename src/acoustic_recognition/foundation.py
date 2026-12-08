"""Adapters for the published SSLAM and AudioMosaic encoder checkpoints."""

from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import sys
from types import ModuleType

import torch
import torch.nn.functional as F
from torchaudio.compliance.kaldi import fbank


REPOSITORIES = {"sslam": "ta012/SSLAM_pretrain",
                "audiomosaic": "hanxunh/AudioMosaic-vit-b16-pretrained"}


@lru_cache(maxsize=1)
def encoder(model, device):
    from huggingface_hub import snapshot_download

    root = os.getenv("ACOUSTIC_FOUNDATION_ROOT")
    path = Path(root) / model if root else Path(snapshot_download(REPOSITORIES[model]))
    if model == "sslam":
        package = ModuleType("_acoustic_sslam_checkpoint")
        package.__path__ = [str(path)]
        sys.modules[package.__name__] = package
        module = import_module(f"{package.__name__}.modeling_eat")
        return module.EATModel.from_pretrained(path).eval().to(device)
    sys.path.insert(0, str(path))
    from load_model import load_pretrained_encoder
    return load_pretrained_encoder(repo_dir=str(path), device=str(device))


def representation(wave, model, device):
    network = encoder(model, device)
    size = 160000
    long = wave.shape[-1] > size
    windows = torch.cat((wave[:, :size], wave[:, -size:]), dim=0) if long else wave
    features = []
    for clip in windows:
        spec = fbank((clip - clip.mean()).unsqueeze(0), htk_compat=True, sample_frequency=16000,
                     use_energy=False, window_type="hanning", num_mel_bins=128, dither=0, frame_shift=10)
        spec = F.pad(spec, (0, 0, 0, max(0, 1024 - spec.shape[0])))[:1024]
        features.append(spec)
    spec = torch.stack(features).unsqueeze(1)
    if model == "sslam":
        # The SSLAM release follows EAT's input normalization.
        tokens = network.extract_features((spec + 4.268) / (2 * 4.569))
    else:
        tokens = network.forward_features((spec + 4.2677393) / 4.5689974)
    embedding = tokens[:, 1:].mean(dim=1)
    if long:
        leading, trailing = embedding.chunk(2, dim=0)
        embedding = (leading + trailing) / 2
    return embedding.unsqueeze(1)
