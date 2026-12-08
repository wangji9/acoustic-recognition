"""Normal-only CLAP semantic calibration and a semantic teacher for an audio adapter."""

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from . import reference_bank


class Student(nn.Module):
    def __init__(self, dimensions):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(dimensions, 96), nn.GELU(), nn.Linear(96, dimensions))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def forward(self, data):
        return F.normalize(data + self.update(data), dim=-1)


def hypotheses(device):
    path = Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"]) / "clap/semantic-prompts.npz"
    return F.normalize(torch.as_tensor(np.load(path)["embeddings"], device=device), dim=-1)


def semantic_scores(data, text):
    similarities = data @ text.T
    return similarities[:, 4:].logsumexp(dim=-1) - similarities[:, :4].logsumexp(dim=-1)


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features, device=device).flatten(1), dim=-1)
    text = hypotheses(device)
    state, history = {}, []
    if config["strategy"] == "student":
        model = Student(data.shape[-1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=2e-5)
        stopping = EarlyStopping(config)
        best = float("inf")

        def objective(batch, noise):
            teacher = (batch @ text.T / 0.07).softmax(dim=-1)
            modified = model(F.normalize(batch + noise, dim=-1))
            distill = F.kl_div((modified @ text.T / 0.07).log_softmax(dim=-1), teacher, reduction="batchmean")
            retain = (1 - (modified * batch).sum(dim=-1)).mean()
            contrast = modified @ batch.T / 0.07
            return distill + 0.2 * retain + 0.1 * F.cross_entropy(contrast, torch.arange(len(batch), device=device))

        for epoch in range(1, config["epochs"] + 1):
            on_train(epoch)
            model.train()
            total = 0.0
            for indices in torch.randperm(len(train), device=device).split(config["batch_size"]):
                batch = data[train][indices]
                optimizer.zero_grad(set_to_none=True)
                loss = objective(batch, 0.03 * torch.randn_like(batch))
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            on_validate(epoch)
            model.eval()
            with torch.no_grad():
                generator = torch.Generator(device=device).manual_seed(config["seed"])
                batch = data[validation]
                noise = 0.03 * torch.randn(batch.shape, device=device, generator=generator)
                value = objective(batch, noise).item()
            row = {"epoch": epoch, "train_loss": total / len(train), "validation_loss": value,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
            history.append(row)
            on_epoch(row)
            if value < best:
                best = value
                state.update(best_epoch=epoch, weights={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
            if stopping.reached(epoch, value):
                break
            scheduler.step()
        model.load_state_dict(state["weights"])
        model.eval()
        with torch.no_grad():
            data = model(data)
    raw = semantic_scores(data[validation], text)
    state["semantic_center"] = raw.median().cpu()
    state["semantic_scale"] = (raw.quantile(0.75) - raw.quantile(0.25)).clamp_min(1e-4).cpu()
    state["reference"], _ = reference_bank.fit(data.cpu().numpy()[:, None], train, domains, {**config, "model": "prototype"})
    return state, history


@torch.no_grad()
def predict(features, state, config, device):
    data = F.normalize(torch.as_tensor(features, device=device).flatten(1), dim=-1)
    if "weights" in state:
        model = Student(data.shape[-1]).to(device)
        model.load_state_dict(state["weights"])
        model.eval()
        data = model(data)
    semantic = semantic_scores(data, hypotheses(device))
    if config["strategy"] == "zero":
        return semantic.cpu().numpy()
    memory = reference_bank.predict(data.cpu().numpy()[:, None], state["reference"], {**config, "model": "prototype"})
    # Keep the semantic hypothesis as auxiliary evidence, normalized on normal holdout clips.
    evidence = ((semantic - state["semantic_center"].to(device)) / state["semantic_scale"].to(device)).cpu().numpy()
    return memory + config.get("semantic_weight", 0.002) * evidence
