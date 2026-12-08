"""A normal reference bank over short, position-independent token patches."""

import torch
from torch.nn import functional as F


def patch_vectors(features, config):
    center = F.normalize(features, dim=-1)
    width = config["patch_context"]
    if width == 0:
        return center
    padded = F.pad(center.transpose(1, 2), (width, width), mode="replicate").transpose(1, 2)
    count = center.shape[1]
    past = padded[:, :count]
    future = padded[:, 2 * width:2 * width + count]
    # Keep local level and change separate so a transient does not disappear in an average.
    return F.normalize(torch.cat((center, future - past), dim=-1), dim=-1)


def patch_distances(patches, banks, config):
    scores = []
    for batch in patches.flatten(0, 1).split(256):
        by_domain = []
        for reference in banks:
            distances = 1 - batch @ reference.T
            near = distances.topk(config["k"], largest=False, dim=1).values.mean(dim=1)
            by_domain.append(near.clamp_min(0))
        scores.append(torch.stack(by_domain).amin(dim=0))
    return torch.cat(scores).reshape(patches.shape[:2])


def fit(features, train, validation, domains, config, device):
    data = torch.as_tensor(features, device=device)
    source = domains[train] == "source"
    normal = data[train]
    banks = [patch_vectors(normal[indices], config).flatten(0, 1)
             for indices in (source, ~source) if indices.any()]
    errors = patch_distances(patch_vectors(data[validation], config), banks, config)
    scale = errors.median(dim=0).values
    scale = scale.clamp_min(scale.median() * 0.25 + 1e-6)
    return {"banks": [bank.cpu() for bank in banks], "scale": scale.cpu()}, []


def predict(features, state, config, device):
    patches = patch_vectors(torch.as_tensor(features, device=device), config)
    errors = patch_distances(patches, [bank.to(device) for bank in state["banks"]], config)
    errors = errors / state["scale"].to(device)
    if config["aggregation"] == "top_quarter":
        errors = errors.topk(max(1, errors.shape[1] // 4), dim=1).values
    return errors.mean(dim=1).cpu().numpy()
