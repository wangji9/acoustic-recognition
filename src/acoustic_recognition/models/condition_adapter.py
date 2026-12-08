"""Low-rank adaptation on pseudo-conditions discovered from normal clips."""

import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from . import reference_bank


class ConditionAdapter(nn.Module):
    def __init__(self, dimensions, rank):
        super().__init__()
        self.down = nn.Linear(dimensions, rank, bias=False)
        self.up = nn.Linear(rank, dimensions, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, feature):
        return F.normalize(feature + self.up(F.gelu(self.down(feature))), dim=-1)


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    tensors = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    aggregate = F.normalize(tensors.mean(dim=1), dim=-1)
    source = [i for i in train if domains[i] == "source"]
    clusters = KMeans(n_clusters=config["conditions"], n_init=3, random_state=config["seed"])
    clusters.fit(aggregate[source].cpu().numpy())
    targets = torch.as_tensor(clusters.predict(aggregate.cpu().numpy()), dtype=torch.long, device=device)
    train_features, train_labels = tensors[train], targets[train]
    val_features, val_labels = tensors[validation], targets[validation]
    model = ConditionAdapter(features.shape[-1], config["rank"]).to(device)
    head = nn.Linear(features.shape[-1], config["conditions"]).to(device)
    optimizer = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=config["learning_rate"])
    stopping = EarlyStopping(config)
    history, best = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        accumulated = torch.zeros((), device=device)
        for ids in torch.randperm(len(train), device=device).split(config["batch_size"]):
            original = train_features[ids]
            adapted = model(original)
            # Fit pseudo-conditions while retaining the frozen encoder's geometry.
            loss = F.cross_entropy(head(adapted.mean(dim=1)) * 12, train_labels[ids])
            penalty = (1 - (adapted * original).sum(dim=-1)).mean()
            optimizer.zero_grad(set_to_none=True)
            (loss + config["anchor_strength"] * penalty).backward()
            optimizer.step()
            accumulated += loss.detach() * len(ids)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            score = F.cross_entropy(head(model(val_features).mean(dim=1)) * 12, val_labels).item()
        row = {"epoch": epoch, "train_loss": accumulated.item() / len(train),
               "validation_loss": score}
        history.append(row)
        on_epoch(row)
        if score < best:
            best = score
            state = {"best_epoch": epoch, "weights": {k: v.detach().to("cpu", copy=True)
                                                      for k, v in model.state_dict().items()}}
        if stopping.reached(epoch, score):
            break
    model.load_state_dict(state["weights"])
    with torch.inference_mode():
        adapted = model(tensors).cpu().numpy()
    state["bank"], _ = reference_bank.fit(adapted, train, domains, {**config, "model": "prototype"})
    return state, history


@torch.inference_mode()
def predict(features, state, config, device):
    model = ConditionAdapter(features.shape[-1], config["rank"]).to(device)
    model.load_state_dict(state["weights"])
    data = F.normalize(torch.as_tensor(features, device=device), dim=-1)
    return reference_bank.predict(model(data).cpu().numpy(), state["bank"], {**config, "model": "prototype"})
