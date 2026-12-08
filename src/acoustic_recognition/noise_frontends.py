"""Signal-level two-channel noise-reduction controls at 16 kHz."""

import torch
from torch.nn import functional as F


def enhanced_waveforms(wave):
    near, far = wave.unbind(dim=1)
    window = torch.hann_window(512, device=wave.device)
    spectra = torch.stft(wave.flatten(0, 1), 512, hop_length=128, window=window, return_complex=True)
    near_spec, far_spec = spectra.unflatten(0, wave.shape[:2]).unbind(dim=1)
    near_power, far_power = near_spec.abs().square(), far_spec.abs().square()
    # The lower energy ratio limits estimated noise when the near microphone is target-dominant.
    ratio = (near_power / far_power.clamp_min(1e-8)).quantile(0.2, dim=-1, keepdim=True)
    noise = far_power * ratio
    power_ratio = noise / near_power.clamp_min(1e-8)
    subtract = (1 - power_ratio.sqrt()).clamp(0.2, 1.0)
    smooth = F.avg_pool1d(near_power, 5, stride=1, padding=2, count_include_pad=False)
    wiener = (1 - noise / smooth.clamp_min(1e-8)).clamp(0.2, 1.0)
    magnitudes = torch.stack((subtract, wiener), dim=1) * near_spec.unsqueeze(1)
    cleaned = torch.istft(magnitudes.flatten(0, 1), 512, hop_length=128, window=window,
                          length=near.shape[-1]).unflatten(0, (len(near), 2))

    product = torch.fft.rfft(near) * torch.fft.rfft(far).conj()
    phat = torch.fft.irfft(product / product.abs().clamp_min(1e-8), n=near.shape[-1])
    limit = 32  # two milliseconds at 16 kHz
    lag = torch.cat((phat[:, -limit:], phat[:, :limit + 1]), dim=1).argmax(dim=1) - limit
    clock = torch.arange(near.shape[-1], device=wave.device)[None] - lag[:, None]
    shifted = far.gather(1, clock.clamp(0, far.shape[-1] - 1))
    gain = near.square().mean(dim=-1, keepdim=True).div(far.square().mean(dim=-1, keepdim=True).clamp_min(1e-8)).sqrt()
    beam = (0.75 * near + 0.25 * gain.clamp(max=4.0) * shifted)[:, None]
    return torch.cat((cleaned, beam), dim=1)
