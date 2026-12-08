"""Budgeted channel/window queries and a learned utility policy over frozen BEATs tokens."""

import torch
from torch.nn import functional as F


def scan(data):
    """Information available from a low-dimensional scan before full-distance queries."""
    low = data[..., :16]
    change = (low - low.roll(1, dims=2)).square().mean(dim=-1)
    disagreement = (low[:, 0] - low[:, 1]).square().mean(dim=-1)
    return torch.stack((change, disagreement[:, None].expand_as(change), low.square().mean(dim=-1)), dim=-1)


def distances(query, banks, channels, positions):
    scores = []
    for channel, position in zip(channels, positions, strict=True):
        # Each reference is a normal clip window from the selected microphone.
        bank = banks[channel]
        scores.append((1 - query[channel, position] @ bank.T).topk(3, largest=False).values.mean().clamp_min(0))
    return torch.stack(scores)


def fit(features, train, validation, config, device):
    data = F.normalize(torch.as_tensor(features, dtype=torch.float32, device=device), dim=-1)
    banks = data[train].transpose(0, 1).flatten(1, 2)
    design = scan(data[train]).flatten(0, 2)
    # Leave the entire query clip out of the reference bank when learning utility.
    target = []
    for index, clip in enumerate(data[train]):
        for channel in range(2):
            matrix = (1 - clip[channel] @ banks[channel].T).clamp_min(0)
            matrix[:, index * clip.shape[1]:(index + 1) * clip.shape[1]] = float("inf")
            target.extend(matrix.topk(3, largest=False, dim=1).values.mean(dim=1))
    targets = torch.stack(target)
    augmented = torch.cat((design, torch.ones(len(design), 1, device=device)), dim=-1)
    penalty = torch.eye(augmented.shape[1], device=device) * 0.1
    policy = torch.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ targets)
    state = {"banks": banks.cpu(), "policy": policy.cpu()}
    return state, []


@torch.no_grad()
def predict(features, state, config, device):
    data = F.normalize(torch.as_tensor(features, dtype=torch.float32, device=device), dim=-1)
    banks = state["banks"].to(device)
    policy = state["policy"].to(device)
    budget = config.get("query_budget", 4)
    outputs = []
    for clip, hints in zip(data, scan(data), strict=True):
        if config["strategy"] == "uniform":
            positions = torch.linspace(0, clip.shape[1] - 1, budget, device=device).round().long()
            channels = torch.zeros(budget, dtype=torch.long, device=device)
        else:
            clues = torch.cat((hints, torch.ones(*hints.shape[:-1], 1, device=device)), dim=-1) @ policy
            # Query candidates with highest predicted normal-distance utility, with an optional far-channel penalty.
            clues[1] *= config.get("far_utility", 0.5)
            actions = clues.flatten().topk(budget).indices
            channels, positions = actions // clip.shape[1], actions % clip.shape[1]
        costs = distances(clip, banks, channels.tolist(), positions.tolist())
        outputs.append(costs.topk(max(1, budget // 2)).values.mean())
    return torch.stack(outputs).cpu().numpy()
