"""Clip embeddings for the normal-reference detectors."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from math import gcd

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy.signal import resample_poly
from .foundation import REPOSITORIES, representation


@lru_cache(maxsize=1)
def dasheng_encoder(device):
    from dasheng import dasheng_base

    return dasheng_base().eval().to(device)


@lru_cache(maxsize=1)
def noise_aware_encoder(model_id, device):
    from nassl.utils.restore import restore_model

    return restore_model(model_id=model_id, device=str(device)).eval()


def read_audio(path):
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 16000:
        ratio = gcd(rate, 16000)
        waveform = resample_poly(waveform, 16000 // ratio, rate // ratio, axis=0)
    return waveform.T


@torch.inference_mode()
def extract(paths, feature, device, batch_size, progress=lambda *_: None):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=320, n_mels=64,
    ).to(device) if feature in ("logmel", "logmel_temporal") else None
    progress(0, len(paths))
    noise_aware = feature.startswith("dcase2026_na")
    frequency_grid = feature.endswith("_grid")
    if noise_aware:
        encoder = noise_aware_encoder(feature.removesuffix("_grid"), device)
    elif feature == "dasheng":
        encoder = dasheng_encoder(device)
    else:
        encoder = None
    batches = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(paths), batch_size):
            clips = list(pool.map(read_audio, paths[offset:offset + batch_size]))
            for _, group in groupby(clips, key=lambda clip: clip.shape):
                wave = torch.from_numpy(np.stack(list(group))).to(device)
                clips_count, channels, samples = wave.shape
                if feature in REPOSITORIES:
                    batches.append(representation(wave[:, 0], feature, device).cpu())
                    continue
                if noise_aware:
                    tokens = encoder(wave[:, 0], wave[:, 1])
                    if frequency_grid:
                        bands = 128 // encoder.patch_embedding.stride[1]
                        grid = tokens.reshape(clips_count, -1, bands, tokens.shape[-1])
                        means = grid.mean(dim=1)
                        deviations = (grid - means[:, None]).norm(dim=-1)
                        relative = deviations / deviations.amax(dim=1, keepdim=True).clamp_min(1e-8)
                        views = [tokens.mean(dim=1, keepdim=True), means]
                        for strength in (4, 8):
                            weights = (1 + relative) ** strength
                            weights = weights / weights.sum(dim=1, keepdim=True)
                            views.append((grid * weights.unsqueeze(-1)).sum(dim=1))
                        # The four time bins support a separately scored short-event view.
                        bins = F.adaptive_avg_pool1d(grid.mean(dim=2).transpose(1, 2), 4).transpose(1, 2)
                        views.append(bins)
                        embedding = torch.cat(views, dim=1)
                    else:
                        embedding = tokens.mean(dim=1)
                    batches.append(embedding[:, None].cpu())
                    continue
                wave = wave.reshape(-1, samples)
                if encoder is None:
                    logmel = mel(wave).clamp_min(1e-8).log()
                    if feature == "logmel_temporal":
                        embedding = F.adaptive_avg_pool1d(logmel, 16).transpose(-1, -2)
                    else:
                        embedding = torch.cat((logmel.mean(-1), logmel.std(-1)), dim=-1)
                else:
                    embedding = encoder(wave).mean(dim=1)
                batches.append(embedding.reshape(clips_count, channels, *embedding.shape[1:]).cpu())
            progress(min(offset + batch_size, len(paths)), len(paths))
    return torch.cat(batches).numpy()


def select_channels(features, channels):
    if channels == "paired":
        return features
    near = features[:, 0]
    if channels in ("bands", "bands_rdp4", "bands_rdp8", "time_bins"):
        bands = (near.shape[1] - 5) // 3
        views = {"bands": slice(1, 1 + bands), "bands_rdp4": slice(1 + bands, 1 + 2 * bands),
                 "bands_rdp8": slice(1 + 2 * bands, 1 + 3 * bands), "time_bins": slice(-4, None)}
        return near[:, views[channels]]
    if channels == "near":
        return near
    far = features[:, 1]
    if channels == "far":
        return far
    if channels == "difference":
        return near - far
    return np.concatenate((near, far), axis=1)
