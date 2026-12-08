"""Learn to detect synthetic time-patch replacements in normal recordings."""

import torch
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from .temporal_tokens import TemporalTokens


def corrupted_loss(model, normal, generator):
    count, steps, _ = normal.shape
    positions = torch.arange(steps, device=normal.device)
    start = torch.randint(steps, (count, 1), device=normal.device, generator=generator)
    replaced = (positions - start).remainder(steps) < steps // 4
    source = normal.roll(1, dims=0)
    source = source.roll(steps // 4, dims=1)
    changed = torch.where(replaced.unsqueeze(-1), 0.85 * source + 0.15 * normal, normal)
    visible = torch.zeros_like(replaced)
    clean, altered = model(torch.cat((normal, changed)), visible.repeat(2, 1)).squeeze(-1).chunk(2)
    return (F.softplus(-altered[replaced]).mean() +
            0.5 * F.softplus(altered[~replaced]).mean() + 0.5 * F.softplus(clean).mean())


def fit(features, train, validation, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    mean = data[train].mean(dim=(0, 1))
    scale = data[train].std(dim=(0, 1), correction=0).clamp_min(1e-4)
    normal, heldout = (data[train] - mean) / scale, (data[validation] - mean) / scale
    model = TemporalTokens(*data.shape[1:], config, output_size=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    stopping = EarlyStopping(config)
    history, best = [], float("inf")
    state = {"mean": mean.cpu(), "scale": scale.cpu()}
    val_generator = torch.Generator(device=device)
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = torch.zeros((), device=device)
        for batch in normal[torch.randperm(len(normal), device=device)].split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = corrupted_loss(model, batch, None)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            val_generator.manual_seed(config["seed"])
            validation_loss = corrupted_loss(model, heldout, val_generator).item()
        row = {"epoch": epoch, "train_loss": total.item() / len(normal), "validation_loss": validation_loss}
        history.append(row)
        on_epoch(row)
        if validation_loss < best:
            best = validation_loss
            state.update(best_epoch=epoch, weights={key: value.detach().to("cpu", copy=True)
                                                   for key, value in model.state_dict().items()})
        if stopping.reached(epoch, validation_loss):
            break
    return state, history


@torch.no_grad()
def predict(features, state, config, device):
    data = torch.as_tensor(features, dtype=torch.float32, device=device)
    model = TemporalTokens(*data.shape[1:], config, output_size=1).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    input_tokens = (data - state["mean"].to(device)) / state["scale"].to(device)
    scores = []
    for clips in input_tokens.split(128):
        visible = torch.zeros(clips.shape[:2], dtype=torch.bool, device=device)
        tokens = model(clips, visible).squeeze(-1)
        scores.append(tokens.topk(max(1, tokens.shape[1] // 4), dim=1).values.mean(dim=1))
    return torch.cat(scores).cpu().numpy()
