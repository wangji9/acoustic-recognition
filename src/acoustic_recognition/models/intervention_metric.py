"""Learn machine-sensitive directions from within-recording noise interventions."""

import torch
from torch.nn import functional as F

from . import reference_bank


def encoding(data, state):
    original = data[:, :2].transpose(1, 2).flatten(2)
    z = (original - state["center"]) @ state["projection"]
    return torch.cat((z.mean(1), z.std(1, unbiased=False)), dim=-1)[:, None]


def fit(features, train, domains, config, device):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    before, after = data[train].chunk(2, dim=1)
    before, after = [x.transpose(1, 2).flatten(2).flatten(0, 1) for x in (before, after)]
    center = before.mean(0)
    rank = config["components"]
    _, values, axes = torch.pca_lowrank(before - center, q=rank * 2, niter=3, center=False)
    whitening = axes / (values / len(before)**0.5).clamp_min(1e-5)
    displacement = (after - before) @ whitening
    _, vec = torch.linalg.eigh(displacement.T @ displacement / len(displacement))
    projection = whitening @ vec[:, :rank] if config["invariant"] else whitening[:, :rank]
    state = dict(center=center, projection=projection)
    embedded = encoding(data, state).cpu().numpy()
    bank, _ = reference_bank.fit(embedded, train, domains, {**config, "model": "prototype"})
    return dict(center=center.cpu(), projection=projection.cpu(), bank=bank), []


@torch.inference_mode()
def predict(features, state, config, device):
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    metric = {k: state[k].to(device) for k in ("center", "projection")}
    return reference_bank.predict(encoding(data, metric).cpu().numpy(), state["bank"], {**config, "model": "prototype"})
