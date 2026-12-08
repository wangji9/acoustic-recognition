"""Noise-conditioned gating and contrastive adaptation using only normal clips."""

import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from . import reference_bank


class NormalAdapter(nn.Module):
    def __init__(self, dimensions, config):
        super().__init__()
        self.gated = config["adaptation"] == "gate"
        width = config["adapter_width"]
        self.down = nn.Linear(dimensions * (3 if self.gated else 1), width)
        self.up = nn.Linear(width, dimensions)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, value):
        if self.gated:
            near, far = value.unbind(dim=1)
            hints = torch.cat((near, far, near - far), dim=-1)
            gate = torch.sigmoid(2 + self.up(F.gelu(self.down(hints))))
            return F.normalize(near * gate, dim=-1).unsqueeze(1)
        update = self.up(F.gelu(self.down(value)))
        return F.normalize(value + update, dim=-1)


def objective(model, clips, target, config, generator):
    strength = config["augmentation_strength"]
    if model.gated:
        near, far = clips.unbind(dim=1)
        nuisance = far.roll(1, dims=0)
        near_mixed = F.normalize(near + strength * nuisance, dim=-1)
        far_mixed = F.normalize(far + 2 * strength * nuisance, dim=-1)
        recovered = model(torch.stack((near_mixed, far_mixed), dim=1)).squeeze(1)
        real = model(clips).squeeze(1)
        return (1 - (recovered * near).sum(dim=-1)).mean() + 0.3 * (1 - (real * near).sum(dim=-1)).mean()

    noise = torch.randn(clips.shape, device=clips.device, generator=generator) * strength / clips.shape[-1] ** 0.5
    first, second = model(F.normalize(clips + noise, dim=-1)), model(F.normalize(clips - noise, dim=-1))
    first = F.normalize(first.mean(dim=1), dim=-1)
    second = F.normalize(second.mean(dim=1), dim=-1)
    logits = first @ second.T / 0.12
    labels = torch.arange(len(clips), device=clips.device)
    contrastive = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    clean = model(clips)
    anchor = (1 - (clean * clips).sum(dim=-1)).mean()
    pooled = clean.mean(dim=1)
    sour, targ = (~target).float(), target.float()
    delta = (sour @ pooled) / sour.sum().clamp_min(1) - (targ @ pooled) / targ.sum().clamp_min(1)
    aligned = delta.square().sum() * (sour.any() & targ.any())
    return contrastive + 0.5 * anchor + config["domain_weight"] * aligned


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    target = torch.as_tensor(domains == "target", device=device)
    model = NormalAdapter(data.shape[-1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config["learning_rate"] * 0.02)
        if config.get("cosine_schedule") else None)
    stopping = EarlyStopping(config)
    train_data, heldout = data[train], data[validation]
    train_target, val_target = target[train], target[validation]
    generator = torch.Generator(device=device)
    history, best = [], float("inf")
    state = {}
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(train), device=device).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, train_data[indices], train_target[indices], config, None)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            generator.manual_seed(config["seed"])
            value = objective(model, heldout, val_target, config, generator).item()
        row = {"epoch": epoch, "train_loss": total.item() / len(train), "validation_loss": value,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        on_epoch(row)
        if value < best:
            best = value
            state = {"best_epoch": epoch, "weights": {key: val.detach().to("cpu", copy=True)
                                                      for key, val in model.state_dict().items()}}
        if stopping.reached(epoch, value):
            break
        if scheduler is not None:
            scheduler.step()
    model.load_state_dict(state["weights"])
    with torch.inference_mode():
        adapted = model(data).cpu().numpy()
    state["reference"], _ = reference_bank.fit(adapted, train, domains, {**config, "model": "prototype"})
    return state, history


@torch.inference_mode()
def predict(features, state, config, device):
    model = NormalAdapter(features.shape[-1], config).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    adapted = model(F.normalize(torch.as_tensor(features, device=device), dim=-1)).cpu().numpy()
    return reference_bank.predict(adapted, state["reference"], {**config, "model": "prototype"})
