"""Fit on normal clips and select neural checkpoints using normal validation."""

from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import DataLoader

from .models.dense_ae import DenseAE, predict


def fit_model(features, train, validation, config, device):
    mean = features[train].mean(axis=0)
    scale = features[train].std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    state = {"mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale)}
    if config["model"] == "knn":
        state["reference"] = torch.from_numpy(normalized[train])
        return state, []

    torch.manual_seed(config["seed"])
    model = DenseAE(features.shape[1], config["bottleneck"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batches = DataLoader(torch.from_numpy(normalized[train]),
                         batch_size=config["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(config["seed"]))
    history, best_loss = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for batch in batches:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = model.scores(batch).mean()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)
        val_loss = float(np.mean(predict(model, normalized[validation], device)))
        history.append({"epoch": epoch, "train_loss": train_loss / len(train),
                        "validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            state.update(best_epoch=epoch, weights=deepcopy(model.state_dict()))
    return state, history
