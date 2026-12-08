"""Predict masked frozen-encoder frequency bands from the observed bands."""

import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping


class MaskedBand(nn.Module):
    def __init__(self, bands, dimensions, width):
        super().__init__()
        self.project = nn.Linear(dimensions, width)
        self.positions = nn.Parameter(torch.randn(bands, width) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(width))
        self.context = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0.05,
                                                  batch_first=True, norm_first=True)
        self.output = nn.Linear(width, dimensions)

    def forward(self, features, masks):
        tokens = torch.where(masks.unsqueeze(-1), self.mask_token, self.project(features))
        return F.normalize(self.output(self.context(tokens + self.positions)), dim=-1)

    @torch.no_grad()
    def scores(self, clips):
        bands = clips.shape[1]
        detector = torch.eye(bands, dtype=torch.bool, device=clips.device)
        all_scores = []
        for batch in clips.split(64):
            expanded = batch.repeat_interleave(bands, dim=0)
            mask = detector.repeat(len(batch), 1)
            predicted = self(expanded, mask)[mask].reshape_as(batch)
            all_scores.append((1 - (predicted * batch).sum(-1)).mean(dim=1))
        return torch.cat(all_scores)


def fit(features, train, validation, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    fit_data, holdout = data[train], data[validation]
    model = MaskedBand(features.shape[1], features.shape[2], config["adapter_width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    stopping = EarlyStopping(config)
    scores, best = [], float("inf")
    state = {}
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        combined = torch.zeros((), device=device)
        for indices in torch.randperm(len(fit_data), device=device).split(config["batch_size"]):
            batch = fit_data[indices]
            mask = F.one_hot(torch.randint(features.shape[1], (len(batch),), device=device),
                             features.shape[1]).bool()
            optimizer.zero_grad(set_to_none=True)
            loss = (1 - (model(batch, mask)[mask] * batch[mask]).sum(-1)).mean()
            loss.backward()
            optimizer.step()
            combined += loss.detach() * len(batch)
        on_validate(epoch)
        model.eval()
        heldout_loss = model.scores(holdout).mean().item()
        record = {"epoch": epoch, "train_loss": combined.item() / len(fit_data),
                  "validation_loss": heldout_loss}
        scores.append(record)
        on_epoch(record)
        if heldout_loss < best:
            best = heldout_loss
            state = {"best_epoch": epoch, "weights": {k: v.detach().to("cpu", copy=True)
                                                      for k, v in model.state_dict().items()}}
        if stopping.reached(epoch, heldout_loss):
            break
    return state, scores


def predict(features, state, config, device):
    model = MaskedBand(features.shape[1], features.shape[2], config["adapter_width"]).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    return model.scores(F.normalize(torch.as_tensor(features, device=device), dim=-1)).cpu().numpy()
