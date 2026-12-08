"""Predict held-out time tokens using the rest of a normal clip."""

import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping


class TemporalTokens(nn.Module):
    def __init__(self, tokens, dimensions, config, output_size=None):
        super().__init__()
        width = config["adapter_width"]
        self.positions = nn.Parameter(torch.randn(tokens, width) * 0.02) if config["position"] else None
        self.project = nn.Linear(dimensions, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        if config["context"] == "tcn":
            self.context = nn.Sequential(
                nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.GELU(),
            )
        else:
            layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.05,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Linear(width, output_size or dimensions)
        self.convolution = config["context"] == "tcn"

    def forward(self, value, mask):
        tokens = torch.where(mask.unsqueeze(-1), self.mask_token, self.project(value))
        if self.positions is not None:
            tokens = tokens + self.positions
        if self.convolution:
            encoded = self.context(tokens.transpose(1, 2)).transpose(1, 2)
        else:
            encoded = self.context(tokens)
        return self.output(tokens + encoded)

    @torch.no_grad()
    def token_errors(self, clips):
        positions = torch.arange(clips.shape[1], device=clips.device)
        masks = positions.remainder(4)[None] == torch.arange(4, device=clips.device)[:, None]
        errors = []
        for batch in clips.split(128):
            tiled = batch.repeat(4, 1, 1)
            all_masks = masks.repeat_interleave(len(batch), dim=0)
            distances = (self(tiled, all_masks) - tiled).square().mean(dim=-1)
            covered = torch.where(all_masks, distances, 0.0)
            errors.append(covered.reshape(4, len(batch), -1).sum(dim=0))
        return torch.cat(errors)


def fit(features, train, validation, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    mean = data[train].mean(dim=(0, 1))
    scale = data[train].std(dim=(0, 1), correction=0).clamp_min(1e-4)
    train_data, val_data = (data[train] - mean) / scale, (data[validation] - mean) / scale
    model = TemporalTokens(*data.shape[1:], config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config["learning_rate"] * 0.02)
        if config.get("cosine_schedule") else None)
    stopping = EarlyStopping(config)
    history, best = [], float("inf")
    state = {"mean": mean.cpu(), "scale": scale.cpu()}
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(train), device=device).split(config["batch_size"]):
            clips = train_data[indices]
            keep_hidden = torch.rand((len(clips), clips.shape[1]), device=device).argsort(dim=1)[:, :clips.shape[1] // 4]
            mask = torch.zeros(clips.shape[:2], dtype=torch.bool, device=device).scatter_(1, keep_hidden, True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(clips, mask)[mask], clips[mask])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(clips)
        on_validate(epoch)
        model.eval()
        val_errors = model.token_errors(val_data)
        val_loss = val_errors.mean().item()
        row = {"epoch": epoch, "train_loss": total.item() / len(train), "validation_loss": val_loss}
        history.append(row)
        on_epoch(row)
        if val_loss < best:
            best = val_loss
            position_scale = val_errors.median(dim=0).values
            position_scale = position_scale.clamp_min(position_scale.median() * 0.25 + 1e-8)
            state.update(best_epoch=epoch, error_scale=position_scale.cpu(),
                         weights={key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()})
        if stopping.reached(epoch, val_loss):
            break
        if scheduler is not None:
            scheduler.step()
    return state, history


def predict(features, state, config, device):
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    model = TemporalTokens(*data.shape[1:], config).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    errors = model.token_errors((data - state["mean"].to(device)) / state["scale"].to(device))
    errors /= state["error_scale"].to(device)
    if config["aggregation"] == "top_quarter":
        errors = errors.topk(max(1, errors.shape[1] // 4), dim=1).values
    return errors.mean(dim=1).cpu().numpy()
