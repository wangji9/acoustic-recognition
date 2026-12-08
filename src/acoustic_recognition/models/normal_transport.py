"""Estimate a latent source/target location model from normal training recordings."""

import torch
from sklearn.covariance import OAS


def summarize(x):
    if x.ndim == 4:
        return x.mean(2, keepdim=True)
    return x


def gate_features(x):
    # Intervention encodings contain two observed and two counterfactual channels.
    return summarize(x[:, :2] if x.ndim == 4 else x).flatten(1)


def fit(features, train, domains, seed, device):
    torch.manual_seed(seed)
    x = torch.as_tensor(features[train], device=device)
    target = torch.as_tensor(domains[train] == "target", device=device)
    pooled = summarize(x)
    shift = pooled[target].mean(0) - pooled[~target].mean(0)
    y = gate_features(x)
    center = y.mean(0)
    _, _, axes = torch.pca_lowrank(y - center, q=32, niter=3, center=False)
    z = (y - center) @ axes
    source, dest = z[~target].mean(0), z[target].mean(0)
    residual = z - torch.where(target[:, None], dest, source)
    precision = OAS(assume_centered=True).fit(residual.cpu().numpy()).precision_
    weight = torch.as_tensor(precision, dtype=z.dtype, device=device) @ (dest - source)
    state = dict(shift=shift, center=center, axes=axes, weight=weight, bias=-0.5 * (dest + source) @ weight)
    transformed = features.copy()
    transformed[[i for i in train if domains[i] == "target"]] -= shift.cpu().numpy()
    return transformed, {k: v.cpu() for k, v in state.items()}


def posterior(features, state):
    x = gate_features(torch.as_tensor(features))
    return (((x - state["center"]) @ state["axes"]) @ state["weight"] + state["bias"]).sigmoid().numpy()
