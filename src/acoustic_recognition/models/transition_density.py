"""Normal switching autoregression and its conditional Gaussian diffusion score."""

import math
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.covariance import OAS


def sequence(features, device):
    x = torch.as_tensor(features, device=device, dtype=torch.float32)
    return x.transpose(1, 2).flatten(2)


def transitions(x, lag):
    history = x.unfold(1, lag, 1)[:, :-1].flatten(2)
    return history, x[:, lag:]


def fit(features, train, config, device):
    torch.manual_seed(config["seed"])
    x = sequence(features[train], device)
    mean = x.mean((0, 1))
    x = x - mean
    flat = x.flatten(0, 1)
    rank = config["components"]
    _, values, vectors = torch.pca_lowrank(flat, q=rank + 8, center=False, niter=3)
    projection = vectors[:, :rank] / (values[:rank] / math.sqrt(len(flat))).clamp_min(1e-5)
    h, y = transitions(x @ projection, config["lag"])
    h, y = h.flatten(0, 1), y.flatten(0, 1)
    labels = KMeans(n_clusters=config["mixtures"], n_init=3, random_state=config["seed"]).fit_predict(h.cpu().numpy())
    means, scales, slopes, offsets, innovations, priors = [], [], [], [], [], []
    for k in range(config["mixtures"]):
        take = torch.as_tensor(labels == k, device=device)
        past, future = h[take], y[take]
        center, offset = past.mean(0), future.mean(0)
        past = past - center
        covariance = past.T @ past
        penalty = config["ridge"] * covariance.diag().mean().clamp_min(1e-5)
        slope = torch.linalg.solve(covariance + penalty * torch.eye(h.size(1), device=device), past.T @ (future - offset))
        means.append(center)
        scales.append(past.square().mean(0).clamp_min(0.01))
        slopes.append(slope)
        offsets.append(offset)
        innovations.append((future - offset - past @ slope).square().mean(0).clamp_min(0.01))
        priors.append(len(past) / len(h))
    state = dict(mean=mean, projection=projection, center=torch.stack(means), variance=torch.stack(scales),
                 slope=torch.stack(slopes), offset=torch.stack(offsets), innovation=torch.stack(innovations),
                 prior=torch.tensor(priors, device=device))
    if config.get("clip_density"):
        clips = sequence(features[train], device)
        stats = torch.cat([clip_statistics(batch, state, config) for batch in clips.split(32)])
        location, scale = stats.mean(0), stats.std(0).clamp_min(1e-4)
        estimator = OAS(assume_centered=True).fit(((stats-location)/scale).cpu().numpy())
        state.update(clip_location=location, clip_scale=scale,
                     precision=torch.as_tensor(estimator.precision_, device=device, dtype=clips.dtype))
    return {k: v.cpu() for k, v in state.items()}, []


def log_gaussian(delta, variance):
    return -0.5 * (delta.square() / variance + variance.log() + math.log(2 * math.pi)).sum(-1)


def diffusion_error(target, forecast, variance, log_prior, seed):
    # Exact conditional score of a Gaussian mixture along a variance-preserving diffusion.
    generator = torch.Generator(device=target.device).manual_seed(seed)
    total = torch.zeros_like(target[..., 0])
    for alpha in (0.2, 0.5, 0.8):
        var = alpha * variance + 1 - alpha
        for _ in range(4):
            eps = torch.randn((1, 1, target.size(-1)), device=target.device, generator=generator)
            noisy = math.sqrt(alpha) * target + math.sqrt(1 - alpha) * eps
            residual = noisy.unsqueeze(-2) - math.sqrt(alpha) * forecast
            posterior = (log_prior + log_gaussian(residual, var)).softmax(-1)
            estimate = (posterior.unsqueeze(-1) * residual / var).sum(-2) * math.sqrt(1 - alpha)
            total += (eps - estimate).square().mean(-1)
    return total / 12


def conditional(x, s, lag):
    h, y = transitions((x - s["mean"]) @ s["projection"], lag)
    past = h.unsqueeze(-2) - s["center"]
    log_mass = log_gaussian(past, s["variance"]) + s["prior"].log()
    forecast = torch.einsum("ntkd,kdf->ntkf", past, s["slope"]) + s["offset"]
    return h, y, log_mass, forecast


def clip_statistics(x, state, config):
    _, target, mass, forecast = conditional(x, state, config["lag"])
    weights = mass.log_softmax(-1)
    if config["model"] == "transition_diffusion":
        score = diffusion_error(target, forecast, state["innovation"], weights, config["seed"])
    else:
        likelihood = log_gaussian(target.unsqueeze(-2)-forecast, state["innovation"])
        score = -(weights+likelihood).logsumexp(-1)/target.size(-1)
    avg = score.mean(1,keepdim=True)
    if config["clip_density"] == "mean":
        return avg
    posterior = weights.exp().unsqueeze(-1)
    mu = (posterior*forecast).sum(-2)
    variance = (posterior*(state["innovation"]+(forecast-mu.unsqueeze(-2)).square())).sum(-2)
    innovation = (target-mu)/variance.clamp_min(1e-5).sqrt()
    return torch.cat([avg,score.std(1,keepdim=True),innovation.mean(1),
                      innovation.square().mean(1).clamp_min(1e-6).log(),weights.exp().mean(1)],dim=1)


@torch.inference_mode()
def predict(features, state, config, device):
    s = {k: v.to(device) for k, v in state.items()}
    scores = []
    for x in sequence(features, device).split(32):
        if config.get("clip_density"):
            delta = (clip_statistics(x,s,config)-s["clip_location"])/s["clip_scale"]
            scores.append(((delta @ s["precision"])*delta).sum(-1))
            continue
        h, y, log_mass, forecast = conditional(x, s, config["lag"])
        weights = log_mass.log_softmax(-1)
        if config["model"] == "transition_diffusion":
            score = diffusion_error(y, forecast, s["innovation"], weights, config["seed"])
        else:
            likelihood = log_gaussian(y.unsqueeze(-2) - forecast, s["innovation"])
            score = -(weights + likelihood).logsumexp(-1) / y.size(-1)
        if config["state_evidence"]:
            score = score - log_mass.logsumexp(-1) / h.size(-1)
        scores.append(score.mean(1))
    return torch.cat(scores).cpu().numpy()
