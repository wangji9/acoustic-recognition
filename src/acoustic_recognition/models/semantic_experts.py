"""Normal acoustic subspaces conditioned on CLAP text posteriors."""

import math
import torch
from torch.nn import functional as F

from .semantic_state import hypotheses


def routing(audio, text, temperature):
    return (audio @ text.T / temperature).softmax(-1)


def fit(features, train, config, device):
    audio = F.normalize(torch.as_tensor(features[train], device=device).flatten(1), dim=-1)
    text = hypotheses(device)[:4]
    weights = routing(audio, text, config["temperature"])
    if config["routing"] == "shuffled":
        generator = torch.Generator(device=device).manual_seed(config["seed"])
        weights = weights[torch.randperm(len(audio), generator=generator, device=device)]
    mass = weights.sum(0)
    center = weights.T @ audio / mass[:, None]
    axes, values, residual = [], [], []
    rank = config["components"]
    for k, w in enumerate(weights.T):
        centered = audio - center[k]
        cov = (centered.T * w) @ centered / mass[k]
        eigvals, eigvecs = torch.linalg.eigh(cov)
        axes.append(eigvecs[:, -rank:])
        values.append(eigvals[-rank:].clamp_min(1e-7))
        residual.append(eigvals[:-rank].mean().clamp_min(1e-7))
    state = dict(center=center, axes=torch.stack(axes), values=torch.stack(values),
                 residual=torch.stack(residual), text=text)
    return {k: v.cpu() for k, v in state.items()}, []


@torch.inference_mode()
def predict(features, state, config, device):
    s = {k: v.to(device) for k, v in state.items()}
    audio = F.normalize(torch.as_tensor(features, device=device).flatten(1), dim=-1)
    delta = audio[:, None] - s["center"]
    coeff = torch.einsum("nkd,kdr->nkr", delta, s["axes"])
    complement = (delta.square().sum(-1) - coeff.square().sum(-1)).clamp_min(0)
    dims = audio.shape[-1] - coeff.shape[-1]
    cost = (coeff.square() / s["values"] + s["values"].log()).sum(-1)
    cost += complement / s["residual"] + dims * s["residual"].log()
    weights = routing(audio, s["text"], config["temperature"]).clamp_min(1e-12)
    return -(weights.log() - 0.5 * cost).logsumexp(-1).cpu().numpy()
