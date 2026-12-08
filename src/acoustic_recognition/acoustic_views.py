"""Time, modulation and two-microphone spectral views of 16 kHz recordings."""

import torch
from torch.nn import functional as F


FEATURES = {"waveform_envelope", "spectral_profile", "envelope_modulation", "stereo_spectral"}


def representation(wave, feature):
    if feature == "waveform_envelope":
        frames = wave.unfold(-1, 640, 320)
        rms = frames.square().mean(dim=-1).clamp_min(1e-12).sqrt()
        peak = frames.abs().amax(dim=-1)
        step = frames.diff(dim=-1).abs().mean(dim=-1)
        crossings = (frames[..., 1:].signbit() != frames[..., :-1].signbit()).float().mean(dim=-1)
        signal = torch.stack((rms.log(), peak.clamp_min(1e-6).log(),
                              step.clamp_min(1e-6).log(), crossings), dim=-2)
        return F.adaptive_avg_pool1d(signal.flatten(0, 1), 16).unflatten(0, wave.shape[:2]).transpose(-1, -2)

    batch, channels, _ = wave.shape
    spec = torch.stft(wave.flatten(0, 1), n_fft=1024, hop_length=256,
                      window=torch.hann_window(1024, device=wave.device), return_complex=True)
    spec = spec.unflatten(0, (batch, channels))
    power = spec.abs().square()
    if feature == "envelope_modulation":
        envelopes = F.adaptive_avg_pool2d(power.flatten(0, 1), (16, power.shape[-1])).clamp_min(1e-8).log()
        frames = max(envelopes.shape[-1], 256)
        fft = torch.fft.rfft(envelopes - envelopes.mean(dim=-1, keepdim=True), n=frames).abs().square()
        hz = torch.fft.rfftfreq(frames, 256 / 16000, device=wave.device)
        limits = (0.3, 1, 2, 4, 8, 16, 30)
        modulation = [fft[..., (hz >= low) & (hz < high)].mean(-1).clamp_min(1e-8).log()
                      for low, high in zip(limits, limits[1:])]
        return torch.stack(modulation, dim=-1).flatten(1).reshape(batch, channels, 1, -1)

    logpower = power.clamp_min(1e-8).log()
    bands = F.adaptive_avg_pool2d(logpower.flatten(0, 1), (64, logpower.shape[-1]))
    if feature == "spectral_profile":
        values = torch.cat((bands.mean(-1), bands.std(-1)), dim=-1)
        return values.reshape(batch, channels, 1, -1)

    cross = (spec[:, 0] * spec[:, 1].conj()).mean(dim=-1)
    coherence = cross.abs().square() / power.mean(dim=-1).prod(dim=1).clamp_min(1e-12)
    coherence = F.adaptive_avg_pool1d(coherence.unsqueeze(1), 64).squeeze(1)
    near, far = bands.reshape(batch, channels, 64, -1).unbind(dim=1)
    relative = near - far
    values = torch.cat((near.mean(-1), relative.mean(-1), relative.std(-1), coherence), dim=-1)
    return values[:, None, None]
