"""Train paradigm-specific heads on independent time-frequency views of normal recordings."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from . import reference_bank
from .semantic_state import hypotheses


MODELS = {"patch_reference", "patch_future", "patch_diffusion", "patch_language", "patch_acquisition", "patch_intervention"}


class PatchModel(nn.Module):
    def __init__(self, dim, bands, config):
        super().__init__()
        width = config["adapter_width"]
        self.kind = config["model"]
        self.down = nn.Linear(dim, width)
        self.up = nn.Linear(width, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.project = nn.Linear(dim, width)
        if self.kind == "patch_future":
            self.forecast = nn.Linear(width, width)
        elif self.kind == "patch_diffusion":
            self.denoise = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, width))
        elif self.kind == "patch_language":
            self.language = nn.Linear(width, 8)
        elif self.kind == "patch_acquisition":
            self.band = nn.Embedding(bands, width)
            self.hidden = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 2 * width))

    def encode(self, tokens):
        return F.normalize(tokens + self.up(F.gelu(self.down(tokens))), dim=-1)

    def posterior(self, z, mask):
        positions = self.band.weight.expand(len(z), -1, -1)
        context = ((z + positions) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        prediction = self.hidden(torch.cat((context[:, None].expand_as(z), positions), dim=-1))
        mu, logvar = prediction.chunk(2, dim=-1)
        return mu, logvar.clamp(-5, 4)

    def loss(self, data, semantic, generator, config):
        clean = data[:, 0]
        output = self.encode(clean)
        # Separate time windows from the same recording are positive pairs.
        a, b = [F.normalize(output[:, i::2].mean((1, 2)), dim=-1) for i in (0, 1)]
        labels = torch.arange(len(a), device=a.device)
        logits = a @ b.T / 0.10
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) * 0.5
        loss = loss + (1 - (output * clean).sum(-1)).mean()
        if self.kind == "patch_reference":
            return loss
        z = F.layer_norm(self.project(output), (self.project.out_features,))
        if self.kind in ("patch_future", "patch_diffusion"):
            past = z[:, :-1].cumsum(1) / torch.arange(1, z.shape[1], device=z.device)[None, :, None, None]
            # Frozen random projection target prevents the future encoder from collapsing.
            future = F.layer_norm(clean[:, 1:] @ self.target_axes, (z.shape[-1],))
            if self.kind == "patch_future":
                query = F.normalize(self.forecast(past), dim=-1)
                logits = torch.einsum("ntbd,mtbd->tbnm", query, F.normalize(future, dim=-1)) / 0.1
                objective = F.cross_entropy(logits.flatten(0, 2), labels.repeat(logits.size(0) * logits.size(1)))
            else:
                alpha = torch.rand((*future.shape[:-1], 1), generator=generator, device=z.device) * 0.96 + 0.02
                noise = torch.randn(future.shape, generator=generator, device=z.device)
                noisy = alpha.sqrt() * future + (1 - alpha).sqrt() * noise
                objective = F.mse_loss(self.denoise(torch.cat((past, noisy, alpha), -1)), noise)
        elif self.kind == "patch_language":
            objective = F.kl_div(self.language(z.mean((1, 2))).log_softmax(-1), semantic, reduction="batchmean")
        elif self.kind == "patch_acquisition":
            bands = z.mean(1)
            order = torch.rand(bands.shape[:2], generator=generator, device=z.device).argsort(1)
            budget = int(torch.randint(1, bands.size(1), (), generator=generator, device=z.device))
            mask = torch.zeros_like(order, dtype=torch.bool).scatter_(1, order[:, :budget], True)
            mu, logvar = self.posterior(bands, mask)
            target = F.layer_norm(clean.mean(1) @ self.target_axes, (z.size(-1),))
            objective = 0.5 * ((target - mu).square() * (-logvar).exp() + logvar)[~mask].mean()
        else:
            altered = self.encode(data[:, 1])
            # Relative to between-recording variance, retaining sensitivity to machine state.
            objective = (output - altered).square().mean() / output.var(0, unbiased=False).mean().clamp_min(1e-7)
        return loss + config["aux_weight"] * objective


def construct(dim, bands, config, device):
    model = PatchModel(dim, bands, config).to(device)
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    directions = torch.randn(dim, config["adapter_width"], generator=generator, device=device)
    model.register_buffer("target_axes", torch.linalg.qr(directions).Q)
    return model


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train, teacher):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    model = construct(data.size(-1), data.size(-2), config, device)
    semantics = None
    if teacher is not None:
        audio = F.normalize(torch.as_tensor(teacher, device=device).flatten(1), dim=-1)
        semantics = (audio @ hypotheses(device).T / 0.05).softmax(-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=1e-5)
    stopping, best = EarlyStopping(config), math.inf
    history = []
    train_ids = torch.as_tensor(train, device=device)
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = 0.0
        for ids in train_ids[torch.randperm(len(train), device=device)].split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(data[ids], semantics[ids] if semantics is not None else None, None, config)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            generator = torch.Generator(device=device).manual_seed(config["seed"])
            value = model.loss(data[validation], semantics[validation] if semantics is not None else None,
                               generator, config).item()
        row = dict(epoch=epoch, train_loss=total / len(train), validation_loss=value,
                   learning_rate=optimizer.param_groups[0]["lr"])
        history.append(row)
        on_epoch(row)
        if value < best:
            best = value
            state = dict(best_epoch=epoch, weights={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if stopping.reached(epoch, value):
            break
        scheduler.step()
    model.load_state_dict(state["weights"])
    with torch.inference_mode():
        encoded = torch.cat([model.encode(batch[:, 0]).mean(1).cpu() for batch in data.split(64)]).numpy()
    state["bank"], _ = reference_bank.fit(encoded, train, domains, {**config, "model": "prototype"})
    return state, history


@torch.inference_mode()
def predict(features, state, config, device):
    data = torch.as_tensor(features[:, 0], device=device)
    model = construct(data.size(-1), data.size(-2), config, device)
    model.load_state_dict(state["weights"])
    model.eval()
    bank_config = {**config, "model": "prototype"}
    if model.kind != "patch_acquisition":
        encoded = model.encode(F.normalize(data, dim=-1)).mean(1).cpu().numpy()
        return reference_bank.predict(encoded, state["bank"], bank_config)
    n, _, bands, _ = data.shape
    z = data.new_zeros(n, bands, model.project.out_features)
    rows = torch.arange(n, device=device)
    mask = torch.zeros(n, bands, dtype=torch.bool, device=device)
    scores = data.new_zeros(n)
    for _ in range(config["query_budget"]):
        _, logvar = model.posterior(z, mask)
        band = logvar.mean(-1).masked_fill(mask, -torch.inf).argmax(1)
        tokens = model.encode(F.normalize(data[rows, :, band], dim=-1))
        z[rows, band] = F.layer_norm(model.project(tokens), (z.shape[-1],)).mean(1)
        mask[rows, band] = True
        for k in band.unique().tolist():
            chosen = band == k
            query = F.normalize(tokens[chosen].mean(1), dim=-1)
            refs = state["bank"]["banks"][k]
            vectors = torch.cat((refs["source"], refs["target"])).to(device)
            scores[chosen] += (1 - query @ vectors.T).amin(1).clamp_min(0)
    return (scores / config["query_budget"]).cpu().numpy()
