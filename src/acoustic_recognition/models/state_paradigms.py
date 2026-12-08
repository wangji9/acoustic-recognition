"""Predictive, conditional generative, and intervention-based models of normal machine audio."""

import torch
from torch import nn
from torch.nn import functional as F

from ..early_stopping import EarlyStopping
from . import reference_bank


MODELS = {"state_predictive", "conditional_diffusion", "causal_disentangle"}


def project(features, state, device):
    data = F.normalize(torch.as_tensor(features, dtype=torch.float32, device=device), dim=-1)
    return ((data - state["center"].to(device)) @ state["axes"].to(device)) / state["scale"].to(device)


class StateModel(nn.Module):
    def __init__(self, dimensions, config):
        super().__init__()
        self.kind = config["model"]
        self.horizons = config.get("horizons", 1)
        self.strategy = config.get("strategy", "base")
        width = config["adapter_width"]
        self.context = nn.GRU(dimensions * 2, width, batch_first=True)
        self.future = nn.Linear(width, self.horizons * dimensions * 2)
        self.noise = nn.Sequential(nn.Linear(dimensions + width + 16, width), nn.SiLU(), nn.Linear(width, dimensions))
        self.steps = nn.Embedding(20, 16)
        self.register_buffer("alpha_bar", (1 - torch.linspace(0.001, 0.25, 20)).cumprod(0))
        self.machine = nn.Sequential(nn.Linear(dimensions * 2, width), nn.GELU(), nn.Linear(width, 32))
        self.environment = nn.Linear(dimensions, 16)
        self.operation = nn.Linear(dimensions, 16)
        self.decoder = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, dimensions * 2))

    def histories(self, data):
        pair = data[:, :2].transpose(1, 2).flatten(-2)
        return self.context(pair[:, :-1])[0]

    def predictions(self, data):
        history = self.histories(data)
        sizes = data.shape[-1]
        estimates = self.future(history).unflatten(-1, (self.horizons, 2, sizes))
        errors = []
        for horizon in range(1, self.horizons + 1):
            length = data.shape[2] - horizon
            truth = data[:, :2, horizon:].transpose(1, 2)
            error = (estimates[:, :length, horizon - 1] - truth).square().mean(dim=-1)
            # Both histories end before the predicted near and far windows.
            cost = error[..., 0] + 0.25 * error[..., 1]
            errors.append(F.pad(cost, (0, horizon - 1)))
        return torch.stack(errors).sum(dim=0) / len(errors)

    def epsilon(self, corrupted, context, steps):
        return self.noise(torch.cat((corrupted, context, self.steps(steps)), dim=-1))

    def diffusion_errors(self, data, generator=None):
        context = self.histories(data)
        target = data[:, 0, 1:]
        steps = torch.randint(20, target.shape[:2], generator=generator, device=data.device)
        noise = torch.randn(target.shape, generator=generator, device=data.device)
        alpha = self.alpha_bar[steps, None]
        corrupted = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        return (self.epsilon(corrupted, context, steps) - noise).square().mean(dim=-1)

    def factors(self, data):
        near, far = data[:, :2].unbind(dim=1)
        machine = self.machine(torch.cat((near, far), dim=-1))
        environment = self.environment(far)
        operation = self.operation(near.mean(dim=1, keepdim=True)).expand(-1, near.shape[1], -1)
        return machine, environment, operation

    def causal_loss(self, data):
        machine, environment, operation = self.factors(data)
        truth = data[:, :2].transpose(1, 2).flatten(-2)
        reconstructed = self.decoder(torch.cat((machine, environment, operation), dim=-1))
        loss = F.mse_loss(reconstructed, truth)
        if self.strategy == "base":
            return loss
        altered_machine, _, _ = self.factors(data[:, 2:])
        invariant = F.mse_loss(machine, altered_machine)
        centered_m = machine.flatten(0, 1) - machine.flatten(0, 1).mean(dim=0)
        centered_e = environment.flatten(0, 1) - environment.flatten(0, 1).mean(dim=0)
        covariance = centered_m.T @ centered_e / len(centered_m)
        variance = F.relu(0.2 - machine.flatten(0, 1).std(dim=0)).mean()
        return loss + self.config_weight * invariant + 0.05 * covariance.square().mean() + 0.1 * variance

    def loss(self, data, generator=None):
        if self.kind == "state_predictive":
            return self.predictions(data).mean()
        if self.kind == "conditional_diffusion":
            return self.diffusion_errors(data, generator).mean()
        return self.causal_loss(data)

    @torch.no_grad()
    def errors(self, data, seed):
        if self.kind == "state_predictive":
            return self.predictions(data)
        if self.kind == "causal_disentangle":
            machine, environment, operation = self.factors(data)
            truth = data[:, :2].transpose(1, 2).flatten(-2)
            return (self.decoder(torch.cat((machine, environment, operation), dim=-1)) - truth).square().mean(dim=-1)
        generator = torch.Generator(device=data.device).manual_seed(seed)
        if self.strategy == "base":
            return torch.stack([self.diffusion_errors(data, generator) for _ in range(4)]).mean(dim=0)
        context = self.histories(data)
        target = data[:, 0, 1:]
        draws = []
        schedule = [19, 16, 13, 10, 7, 4, 1, 0]
        for _ in range(3):
            value = torch.randn(target.shape, generator=generator, device=data.device)
            for index, step in enumerate(schedule):
                steps = torch.full(target.shape[:2], step, device=data.device, dtype=torch.long)
                noise = self.epsilon(value, context, steps)
                alpha = self.alpha_bar[step]
                clean = (value - (1 - alpha).sqrt() * noise) / alpha.sqrt()
                next_alpha = self.alpha_bar[schedule[index + 1]] if index + 1 < len(schedule) else 1.0
                value = next_alpha ** 0.5 * clean + (1 - next_alpha) ** 0.5 * noise
            draws.append(value)
        samples = torch.stack(draws)
        residual = (target - samples.mean(dim=0)).square()
        if self.strategy == "uncertainty":
            residual /= samples.var(dim=0).clamp_min(0.25)
        return residual.mean(dim=-1)


def build(config, device):
    model = StateModel(config.get("state_dimensions", 64), config).to(device)
    model.config_weight = config.get("invariance_weight", 1.0)
    return model


def fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train):
    torch.manual_seed(config["seed"])
    tensor = F.normalize(torch.as_tensor(features, dtype=torch.float32, device=device), dim=-1)
    normal = tensor[train, :2].flatten(0, 2)
    center = normal.mean(dim=0)
    _, singular, axes = torch.pca_lowrank(normal - center, q=config.get("state_dimensions", 64), niter=2, center=False)
    scale = (singular / max(1, len(normal) - 1) ** 0.5).clamp_min(0.02)
    state = {"center": center.cpu(), "axes": axes.cpu(), "scale": scale.cpu()}
    data = project(features, state, device)
    normal, heldout = data[train], data[validation]
    model = build(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=2e-5)
    stopping = EarlyStopping(config)
    history, best = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        total = 0.0
        for indices in torch.randperm(len(train), device=device).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(normal[indices])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            generator = torch.Generator(device=device).manual_seed(config["seed"])
            value = model.loss(heldout, generator).item()
        row = {"epoch": epoch, "train_loss": total / len(train), "validation_loss": value,
               "learning_rate": optimizer.param_groups[0]["lr"]}
        if config["model"] == "causal_disentangle":
            with torch.no_grad():
                original = model.factors(heldout)[0]
                altered = model.factors(heldout[:, 2:])[0]
                spread = original.flatten(0, 1).var(dim=0).mean().clamp_min(1e-6)
                row["intervention_relative_shift"] = ((original - altered).square().mean() / spread).item()
                row["normal_state_variance"] = spread.item()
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
    errors = model.errors(heldout, config["seed"])
    state["error_scale"] = errors.median(dim=0).values.clamp_min(0.05).cpu()
    if config["model"] == "causal_disentangle":
        with torch.no_grad():
            encoded = model.factors(data)[0].mean(dim=1).cpu().numpy()
        state["reference"], _ = reference_bank.fit(encoded[:, None], train, domains, {**config, "model": "prototype"})
    return state, history


@torch.no_grad()
def predict(features, state, config, device):
    model = build(config, device)
    model.load_state_dict(state["weights"])
    model.eval()
    data = project(features, state, device)
    if config["model"] == "causal_disentangle":
        encoded = model.factors(data)[0].mean(dim=1).cpu().numpy()
        return reference_bank.predict(encoded[:, None], state["reference"], {**config, "model": "prototype"})
    errors = model.errors(data, config["seed"]) / state["error_scale"].to(device)
    return errors.topk(max(1, errors.shape[1] // 4), dim=1).values.mean(dim=1).cpu().numpy()
