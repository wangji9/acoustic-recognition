"""Normal acoustic states with a shared covariance and shrunken condition means."""

import numpy as np
from sklearn.covariance import OAS
import torch
from torch.nn import functional as F


def embed(features):
    values = F.normalize(features.reshape(len(features), -1, features.shape[-1]), dim=-1)
    return values.flatten(1)


def fit(features, train, conditions, config, device):
    torch.manual_seed(config["seed"])
    data = embed(torch.as_tensor(features[train], device=device))
    center = data.mean(0)
    rank = config["components"]
    _, _, axes = torch.pca_lowrank(data - center, q=rank + 8, center=False, niter=3)
    axes = axes[:, :rank]
    projected = (data - center) @ axes
    labels = np.asarray(conditions)[train]
    if config["condition_labels"] == "hidden":
        labels = np.zeros(len(labels), dtype=int)
    elif config["condition_labels"] == "shuffled":
        labels = np.random.default_rng(config["seed"]).permutation(labels)
    _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    ids = torch.as_tensor(ids, device=device)
    counts = torch.as_tensor(counts, device=device)
    means = projected.new_zeros(len(counts), rank).index_add_(0, ids, projected) / counts[:, None]
    residual = projected - means[ids]
    covariance = OAS(assume_centered=True).fit(residual.cpu().numpy()).covariance_
    chol = torch.linalg.cholesky(torch.as_tensor(covariance, device=device))
    if len(counts) > 1:
        # One-way random effects, estimated in units of within-condition noise.
        whitened = torch.linalg.solve_triangular(chol, means.T, upper=False).T
        between = (counts * whitened.square().mean(1)).sum() / (len(counts) - 1)
        effective_n = (len(train) - counts.square().sum() / len(train)) / (len(counts) - 1)
        variance = ((between - 1) / effective_n).clamp_min(0)
        means = means * (counts * variance / (1 + counts * variance))[:, None]
    state = dict(center=center, axes=axes, chol=chol, means=means, log_prior=(counts / len(train)).log())
    return {key: value.cpu() for key, value in state.items()}, []


@torch.inference_mode()
def predict(features, state, device):
    tensors = {key: value.to(device) for key, value in state.items()}
    projected = (embed(torch.as_tensor(features, device=device)) - tensors["center"]) @ tensors["axes"]
    residual = projected[:, None] - tensors["means"]
    whitened = torch.linalg.solve_triangular(tensors["chol"], residual.transpose(1, 2), upper=False)
    score = -torch.logsumexp(tensors["log_prior"] - 0.5 * whitened.square().sum(1), dim=1)
    return score.cpu().numpy()
