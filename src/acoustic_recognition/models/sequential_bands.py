"""Sequential band queries under a normal mixture model with a fixed acquisition budget."""

import torch
from sklearn.cluster import KMeans
from torch.nn import functional as F

from .transition_density import log_gaussian


def fit(features, train, domains, config, device):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features[train], device=device), dim=-1).transpose(0, 1)
    center = data.mean(1, keepdim=True)
    rank = config["components"]
    _, singular, axes = torch.pca_lowrank(data - center, q=rank + 8, center=False, niter=3)
    proj = axes[:, :, :rank] / (singular[:, None, :rank] / len(train)**0.5).clamp_min(1e-5)
    values = ((data - center) @ proj).transpose(0, 1)
    if config.get("latent_band_domain"):
        target = torch.as_tensor(domains[train] == "target", device=device)
        shift = values[target].mean(0) - values[~target].mean(0)
        values = values - target[:, None, None] * shift
    labels = KMeans(n_clusters=config["mixtures"], n_init=3, random_state=config["seed"]).fit_predict(
        values.flatten(1).cpu().numpy())
    groups = [values[torch.as_tensor(labels == k, device=device)] for k in range(config["mixtures"])]
    state = dict(center=center, proj=proj, means=torch.stack([g.mean(0) for g in groups]),
                 variance=torch.stack([g.var(0, unbiased=False).clamp_min(0.02) for g in groups]),
                 prior=torch.tensor([len(g) / len(train) for g in groups], device=device))
    if config.get("latent_band_domain"):
        state["means"] = torch.cat((state["means"], state["means"] + shift))
        state["variance"] = state["variance"].repeat(2, 1, 1)
        state["prior"] = state["prior"].repeat(2) / 2
    return {k: v.cpu() for k, v in state.items()}, []


@torch.inference_mode()
def predict(features, state, config, device):
    s = {k: v.to(device) for k, v in state.items()}
    x = torch.as_tensor(features, device=device)
    n, bands, _ = x.shape
    posterior = s["prior"].expand(n, -1)
    cost = x.new_zeros(n)
    used = torch.zeros(n, bands, dtype=torch.bool, device=device)
    rows = torch.arange(n, device=device)
    budget = config["query_budget"]
    for step in range(budget):
        if config["policy"] == "uniform":
            band = torch.full_like(rows, (step * bands) // budget)
        else:
            # Gaussian entropy bound on information gain about the hidden operating mode.
            mean = torch.einsum("nk,kbd->nbd", posterior, s["means"])
            moment = torch.einsum("nk,kbd->nbd", posterior, s["variance"] + s["means"].square())
            log_within = torch.einsum("nk,kbd->nbd", posterior, s["variance"].log())
            gain = ((moment - mean.square()).clamp_min(1e-6).log() - log_within).mean(-1)
            band = gain.masked_fill(used, -torch.inf).argmax(1)
        used[rows, band] = True
        value = F.normalize(x[rows, band], dim=-1) - s["center"][band, 0]
        query = torch.bmm(value.unsqueeze(1), s["proj"][band]).squeeze(1)
        means = s["means"][:, band].transpose(0, 1)
        variance = s["variance"][:, band].transpose(0, 1)
        joint = posterior.clamp_min(1e-30).log() + log_gaussian(query[:, None] - means, variance)
        cost -= joint.logsumexp(1)
        posterior = joint.softmax(1)
    return (cost / budget).cpu().numpy()
