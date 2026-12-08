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
from . import acoustic_views, noise_frontends, public_encoders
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


def band_representations(tokens, encoder, rdp_only):
    bands = 128 // encoder.patch_embedding.stride[1]
    grid = tokens.reshape(len(tokens), -1, bands, tokens.shape[-1])
    means = grid.mean(dim=1)
    deviations = (grid - means[:, None]).norm(dim=-1)
    relative = deviations / deviations.amax(dim=1, keepdim=True).clamp_min(1e-8)

    def relative_pool(strength):
        weights = (1 + relative) ** strength
        weights = weights / weights.sum(dim=1, keepdim=True)
        return (grid * weights.unsqueeze(-1)).sum(dim=1)

    rdp4 = relative_pool(4)
    if rdp_only:
        return rdp4
    bins = F.adaptive_avg_pool1d(grid.mean(dim=2).transpose(1, 2), 4).transpose(1, 2)
    return torch.cat([tokens.mean(dim=1, keepdim=True), means, rdp4, relative_pool(8), bins], dim=1)


@torch.inference_mode()
def extract(paths, feature, device, batch_size, progress=lambda *_: None):
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000, n_fft=1024, hop_length=320, n_mels=64,
    ).to(device) if feature in ("logmel", "logmel_temporal") else None
    progress(0, len(paths))
    noise_aware = feature.startswith("dcase2026_na")
    frequency_grid = feature.endswith("_grid")
    rdp_only = feature.endswith("_rdpbands")
    temporal_grid = feature.endswith("_time24")
    if noise_aware:
        model_id = feature.removesuffix("_grid").removesuffix("_rdpbands").removesuffix("_time24").removesuffix("_segmentbands")
        encoder = noise_aware_encoder(model_id, device)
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
                if noise_aware and feature.endswith("_segmentbands"):
                    segments = F.pad(wave, (0, -samples % 4)).unflatten(-1, (4, -1))
                    near, far = [x.flatten(0, 1) for x in segments.unbind(1)]
                    views = []
                    for gain in (1.0, 0.5):
                        patches = band_representations(encoder(near, far * gain), encoder, True)
                        views.append(patches.unflatten(0, (clips_count, 4)))
                    batches.append(torch.stack(views, dim=1).cpu())
                    continue
                if feature in acoustic_views.FEATURES:
                    batches.append(acoustic_views.representation(wave, feature).cpu())
                    continue
                if feature in public_encoders.TOKEN_FEATURES:
                    batches.append(public_encoders.clip_tokens(wave, feature, device).cpu())
                    continue
                if feature == "beats_layers":
                    views = public_encoders.beats_layers(wave.flatten(0, 1), device)
                    batches.append(views.unflatten(0, (clips_count, channels)).cpu())
                    continue
                if feature == "beats_enhanced":
                    signals = noise_frontends.enhanced_waveforms(wave)
                    views = public_encoders.representation(signals.flatten(0, 1), "beats", device)
                    batches.append(views.squeeze(1).unflatten(0, signals.shape[:2]).unsqueeze(1).cpu())
                    continue
                if feature in public_encoders.FEATURES:
                    batches.append(public_encoders.representation(wave[:, 0], feature, device).cpu())
                    continue
                if feature in REPOSITORIES:
                    batches.append(representation(wave[:, 0], feature, device).cpu())
                    continue
                if noise_aware:
                    tokens = encoder(wave[:, 0], wave[:, 1])
                    if frequency_grid or rdp_only:
                        embedding = band_representations(tokens, encoder, rdp_only)
                    elif temporal_grid:
                        bands = 128 // encoder.patch_embedding.stride[1]
                        time = tokens.reshape(len(tokens), -1, bands, tokens.shape[-1]).mean(dim=2)
                        embedding = F.adaptive_avg_pool1d(time.transpose(1, 2), 24).transpose(1, 2)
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
    if channels == "cyclic_near_power":
        return features[:, 0, :, :, :96].mean(1)
    if channels == "segment_band_mean":
        return features[:, 0].mean(1)
    if channels == "paired":
        return features
    if channels == "trajectory_pair":
        return features[:, :2]
    if channels == "trajectory_raw":
        return features[:, 2]
    near = features[:, 0]
    if channels in ("bands", "bands_rdp4", "bands_rdp8", "time_bins"):
        bands = (near.shape[1] - 5) // 3
        views = {"bands": slice(1, 1 + bands), "bands_rdp4": slice(1 + bands, 1 + 2 * bands),
                 "bands_rdp8": slice(1 + 2 * bands, 1 + 3 * bands), "time_bins": slice(-4, None)}
        return near[:, views[channels]]
    if channels == "near":
        return near
    if channels == "time_mean":
        return near.mean(axis=1, keepdims=True)
    if channels == "segments":
        return near.reshape(len(near), 6, 4, near.shape[-1]).mean(axis=2)
    if channels == "beats_mid":
        return near[:, 2]
    if channels == "beats_stats":
        return near[:, :2].reshape(len(near), -1)
    if channels == "beats_multilayer":
        return np.concatenate((near[:, 0], near[:, 2]), axis=-1)
    if channels in ("spectral_subtraction", "wiener", "beamforming"):
        index = ("spectral_subtraction", "wiener", "beamforming").index(channels)
        return near[:, index]
    far = features[:, 1]
    if channels == "beats_concat":
        return np.concatenate((near[:, 0], far[:, 0]), axis=-1)
    if channels == "beats_add":
        return (near[:, 0] + far[:, 0]) * 0.5
    if channels == "beats_pair":
        return features[:, :, 0]
    if channels == "stereo_tokens":
        return np.concatenate((near, near - far), axis=-1)
    if channels == "concat":
        return np.concatenate((near, far), axis=-1)
    if channels == "far":
        return far
    if channels == "difference":
        return near - far
    return np.concatenate((near, far), axis=1)
