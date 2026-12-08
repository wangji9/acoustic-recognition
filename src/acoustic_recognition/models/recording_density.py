"""Leave-one-recording-out Gaussian kernel density on frozen audio embeddings."""

import math

import torch
from torch.nn import functional as F

from ..early_stopping import EarlyStopping


def project(features, state):
    # Keep the recording axis intact when forming independent frequency views.
    views = F.normalize(features.reshape(len(features), -1, features.shape[-1]), dim=-1).transpose(0, 1)
    return ((views - state["center"]) @ state["axes"]) / state["scale"]


def squared_distances(query, bank):
    return torch.cdist(query, bank).square()


def nll(distances, log_width, dimensions, joint, leave_out=False):
    energy = 0.5 * distances * torch.exp(-2 * log_width) + dimensions * log_width
    if leave_out:
        energy = energy.masked_fill(torch.eye(energy.size(1), device=energy.device, dtype=torch.bool), torch.inf)
    count = energy.size(-1) - int(leave_out)
    if joint:
        loss = (math.log(count) - torch.logsumexp(-energy.sum(0), dim=-1)) / energy.size(0)
    else:
        loss = (math.log(count) - torch.logsumexp(-energy, dim=-1)).mean(0)
    return loss / dimensions + 0.5 * math.log(2 * math.pi)


def mixture_nll(distances, shifted_distances, width, config):
    rank, joint = config["components"], config["joint"]
    source = nll(distances, width, rank, joint)
    if shifted_distances is None:
        return source
    target = nll(shifted_distances, width, rank, joint)
    size = rank * distances.size(0)
    return (math.log(2) - torch.logaddexp(-source * size, -target * size)) / size


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = torch.as_tensor(features, device=device)
    sample = data[train].reshape(len(train), -1, data.shape[-1])
    views = F.normalize(sample, dim=-1).transpose(0, 1)
    center = views.mean(1, keepdim=True)
    rank = config["components"]
    _, singular, axes = torch.pca_lowrank(views - center, q=rank + 8, center=False, niter=3)
    state = {"center": center, "axes": axes[:, :, :rank],
             "scale": (singular[:, None, :rank] / math.sqrt(len(train) - 1)).clamp_min(1e-7)}
    bank = project(data[train], state)
    if config.get("domain_shift"):
        target = torch.as_tensor(domains[train] == "target", device=device)
        shift = bank[:, target].mean(1, keepdim=True) - bank[:, ~target].mean(1, keepdim=True)
        bank = bank - target[None, :, None] * shift
        state["shift"] = shift
    state["bank"] = bank
    training = squared_distances(bank, bank)
    queries = project(data[validation], state)
    heldout = squared_distances(queries, bank)
    shifted = squared_distances(queries - state["shift"], bank) if "shift" in state else None
    width = torch.nn.Parameter(torch.zeros(bank.shape[0], 1, 1, device=device))
    optimizer = torch.optim.Adam([width], lr=config["learning_rate"])
    stopping = EarlyStopping(config)
    history, best = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        optimizer.zero_grad(set_to_none=True)
        loss = nll(training, width, rank, config["joint"], leave_out=True).mean()
        loss.backward()
        optimizer.step()
        on_validate(epoch)
        with torch.no_grad():
            value = mixture_nll(heldout, shifted, width, config).mean().item()
        row = {"epoch": epoch, "train_loss": loss.item(), "validation_loss": value}
        history.append(row)
        on_epoch(row)
        if value < best:
            best = value
            state.update(best_epoch=epoch, log_width=width.detach().clone())
        if stopping.reached(epoch, value):
            break
    return {k: v.cpu() if torch.is_tensor(v) else v for k, v in state.items()}, history


@torch.inference_mode()
def predict(features, state, config, device):
    state = {k: v.to(device) for k, v in state.items() if torch.is_tensor(v)}
    queries = project(torch.as_tensor(features, device=device), state)
    distances = squared_distances(queries, state["bank"])
    shifted = squared_distances(queries - state["shift"], state["bank"]) if "shift" in state else None
    return mixture_nll(distances, shifted, state["log_width"], config).cpu().numpy()
