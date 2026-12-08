"""Time, modulation and two-microphone spectral views of 16 kHz recordings."""

import torch
import torchaudio
from torch.nn import functional as F


FEATURES = {"waveform_envelope", "spectral_profile", "envelope_modulation", "stereo_spectral", "coherent_trajectory",
            "stereo_periodograms", "stereo_cyclic_bands"}


def cyclic_bands(wave):
    """Carrier-band modulation amplitude and cross-microphone modulation phase."""
    count, channels, length = wave.shape
    windows = F.pad(wave, (0, -length % 4)).unflatten(-1, (4, -1))
    spectra = torch.stft(windows.flatten(0, 2), 512, hop_length=64, window=torch.hann_window(512, device=wave.device),
                         center=False, return_complex=True)
    mel = torchaudio.functional.melscale_fbanks(257, 20, 8000, 128, 16000).to(wave.device)
    carrier = mel.reshape(257, 8, 16).sum(-1)
    envelope = (carrier.T @ spectra.abs().square()).clamp_min(1e-9).sqrt().unflatten(0, (count, channels, 4))
    level = envelope.mean(-1, keepdim=True)
    centered = envelope / level.clamp_min(1e-7) - 1
    # One-second Welch windows give the same physical modulation bins across clip lengths.
    frames = centered.unfold(-1, 250, 125)
    mod = torch.fft.rfft(frames * torch.hann_window(250, device=wave.device), dim=-1)[..., 1:97]
    power = mod.abs().square().mean(-2).clamp_min(1e-8)
    cross = (mod[:, 0] * mod[:, 1].conj()).mean(-2) / power.prod(1).sqrt()
    near, far = level.log().unbind(1)
    content = (power[:, 0].log(), power[:, 1].log(), cross.real, cross.imag, near)
    # The counterfactual keeps near sound and normalized modulation fixed while changing far gain.
    return torch.stack([torch.cat((*content, far + gain), -1) for gain in (0., -0.69314718056)], 1)


def coherent_trajectory(wave):
    """Describe successive clip windows with gated stereo spectra and harmonic prominence."""
    count, size, hop = 12, 2048, 512
    windows = F.pad(wave, (0, -wave.shape[-1] % count)).unflatten(-1, (count, -1))
    frames = windows.unfold(-1, size, hop)
    spec = torch.fft.rfft(frames * torch.hann_window(size, device=wave.device))
    power = spec.abs().square()
    near, far = power.unbind(dim=1)
    level_near, level_far = near.mean(dim=-2), far.mean(dim=-2)
    cross = (spec[:, 0] * spec[:, 1].conj()).mean(dim=-2)
    coherence = (cross.abs().square() / (level_near * level_far).clamp_min(1e-10)).clamp(0, 1)
    far_share = level_far / (level_near + level_far).clamp_min(1e-10)
    attenuation = 1 - 0.7 * coherence * far_share
    levels = torch.stack((attenuation * level_near, level_far, level_near), dim=1)
    peak_near, peak_far = near.amax(dim=-2), far.amax(dim=-2)
    crest = torch.stack((peak_near, peak_far, peak_near), dim=1)
    crest = crest / torch.stack((level_near, level_far, level_near), dim=1).clamp_min(1e-10)
    log_level = levels.clamp_min(1e-9).log().flatten(0, 2)
    broadened = F.avg_pool1d(log_level[:, None], 11, 1, 5, count_include_pad=False).squeeze(1)
    prominence = (log_level - broadened).clamp_min(0)
    relative_level = log_level - log_level.mean(dim=-1, keepdim=True)
    envelope = F.adaptive_avg_pool1d(relative_level[:, None], 32).squeeze(1)
    harmonics = F.adaptive_avg_pool1d(prominence[:, None, 1:129], 32).squeeze(1)
    transients = F.adaptive_avg_pool1d(crest.clamp_min(1).log().flatten(0, 2)[:, None], 16).squeeze(1)
    return torch.cat((envelope, harmonics, transients), dim=-1).reshape(len(wave), 3, count, -1)


def representation(wave, feature):
    if feature == "stereo_cyclic_bands":
        return cyclic_bands(wave)
    if feature == "stereo_periodograms":
        # Independent windows prevent a future frame from entering a past observation.
        chunks = F.pad(wave, (0, -wave.shape[-1] % 16)).unflatten(-1, (16, -1))
        frames = chunks.unfold(-1, 2048, 512)
        power = torch.fft.rfft(frames * torch.hann_window(2048, device=wave.device)).abs().square().mean(-2)
        return F.avg_pool1d(power.flatten(0, 2)[:, None, 1:], 4).reshape(*power.shape[:3], 256).clamp_min(1e-9).log()
    if feature == "coherent_trajectory":
        return coherent_trajectory(wave)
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
