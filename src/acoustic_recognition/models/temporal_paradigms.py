"""Causal next-window prediction and diffusion denoising on normal audio tokens."""

import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping


class TokenTransformer(nn.Module):
    def __init__(self, tokens, dimensions, config):
        super().__init__()
        width = config["adapter_width"]
        self.diffusion = config["model"] == "token_diffusion"
        self.paired = config["channels"] == "paired"
        self.local_noise = config.get("local_noise", False)
        self.input = nn.Linear(dimensions * (2 if self.paired else 1), width)
        self.positions = nn.Parameter(torch.randn(tokens, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.05, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.backbone = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(width, dimensions)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if self.diffusion:
            self.steps = nn.Embedding(20, width)
            self.register_buffer("alpha_bar", (1 - torch.linspace(0.001, 0.25, 20)).cumprod(0))
        if self.local_noise:
            self.corruption = nn.Parameter(torch.zeros(width))

    def predict_next(self, clips):
        near = clips[:, 0] if self.paired else clips
        input_tokens = near[:, :-1]
        if self.paired:
            inputs = torch.cat((input_tokens, clips[:, 1, 1:]), dim=-1)
        else:
            inputs = input_tokens
        positions = self.positions[:inputs.shape[1]]
        hidden = self.input(inputs) + positions
        steps = inputs.shape[1]
        causal = torch.ones((steps, steps), dtype=torch.bool, device=inputs.device).triu(1)
        predicted = input_tokens + self.output(self.backbone(hidden, mask=causal))
        return (predicted - near[:, 1:]).square().mean(dim=-1)

    def predict_noise(self, clips, noise, steps, mask=None):
        alpha = self.alpha_bar[steps].view(-1, 1, 1)
        corrupted = alpha.sqrt() * clips + (1 - alpha).sqrt() * noise
        if mask is not None:
            corrupted = torch.where(mask.unsqueeze(-1), corrupted, clips)
        hidden = self.input(corrupted) + self.positions + self.steps(steps)[:, None]
        if mask is not None:
            hidden = hidden + mask.unsqueeze(-1) * self.corruption
        predicted = self.output(self.backbone(hidden))
        return (predicted - noise).square().mean(dim=-1)

    def training_errors(self, clips):
        if not self.diffusion:
            return self.predict_next(clips)
        steps = torch.randint(len(self.alpha_bar), (len(clips),), device=clips.device)
        noise = torch.randn_like(clips)
        if not self.local_noise:
            return self.predict_noise(clips, noise, steps)
        length = clips.shape[1]
        start = torch.randint(length, (len(clips), 1), device=clips.device)
        mask = (torch.arange(length, device=clips.device) - start).remainder(length) < 2
        return self.predict_noise(clips, noise, steps, mask)[mask]

    @torch.no_grad()
    def stable_errors(self, clips, seed):
        if not self.diffusion:
            return torch.cat([self.predict_next(batch) for batch in clips.split(128)])
        rand = torch.Generator(device=clips.device).manual_seed(seed)
        shared_noise = torch.randn((1, *clips.shape[1:]), generator=rand, device=clips.device)
        positions = torch.arange(clips.shape[1], device=clips.device)
        blocks = (positions[None] // 2) == torch.arange((clips.shape[1] + 1) // 2, device=clips.device)[:, None]
        estimates = []
        for batch in clips.split(64):
            if self.local_noise:
                source = batch.repeat(len(blocks), 1, 1)
                mask = blocks.repeat_interleave(len(batch), dim=0)
            else:
                source = batch
                mask = None
            noise = shared_noise.expand_as(batch)
            if self.local_noise:
                noise = noise.repeat(len(blocks), 1, 1)
            values = []
            for index in (3, 9, 15):
                steps = torch.full((len(source),), index, device=batch.device)
                values.extend((self.predict_noise(source, noise, steps, mask), self.predict_noise(source, -noise, steps, mask)))
            estimate = torch.stack(values).mean(dim=0)
            if mask is not None:
                estimate = torch.where(mask, estimate, 0).reshape(len(blocks), len(batch), -1).sum(dim=0)
            estimates.append(estimate)
        return torch.cat(estimates)


def fit(features, train, validation, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    axes = (0, 2) if config["channels"] == "paired" else (0, 1)
    reference = data[train]
    center = reference.mean(dim=axes, keepdim=True)
    scale = reference.std(dim=axes, keepdim=True, correction=0).clamp_min(1e-4)
    normal, heldout = (reference - center) / scale, (data[validation] - center) / scale
    model = TokenTransformer(data.shape[-2], data.shape[-1], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"],
                                                           eta_min=config["learning_rate"] * 0.02)
    stopping = EarlyStopping(config)
    state = {"center": center.cpu(), "scale": scale.cpu()}
    history, best_loss = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(train), device=device).split(config["batch_size"]):
            batch = normal[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_errors(batch).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        on_validate(epoch)
        model.eval()
        errors = model.stable_errors(heldout, config["seed"])
        value = errors.mean().item()
        row = {"epoch": epoch, "train_loss": total.item() / len(train), "validation_loss": value,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        on_epoch(row)
        if value < best_loss:
            best_loss = value
            normal_errors = errors.median(dim=0).values
            normal_errors = normal_errors.clamp_min(normal_errors.median() * 0.25 + 1e-8)
            state.update(best_epoch=epoch, error_scale=normal_errors.cpu(),
                         weights={key: val.detach().to("cpu", copy=True) for key, val in model.state_dict().items()})
        if stopping.reached(epoch, value):
            break
        scheduler.step()
    return state, history


@torch.no_grad()
def predict(features, state, config, device):
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    model = TokenTransformer(data.shape[-2], data.shape[-1], config).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    scaled = (data - state["center"].to(device)) / state["scale"].to(device)
    errors = model.stable_errors(scaled, config["seed"]) / state["error_scale"].to(device)
    if config["aggregation"] == "top_quarter":
        errors = errors.topk(max(1, errors.shape[1] // 4), dim=1).values
    return errors.mean(dim=1).cpu().numpy()
