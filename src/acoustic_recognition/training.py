"""Fit on normal clips and select neural checkpoints using normal validation."""

import torch
from torch.utils.data import DataLoader

from .early_stopping import EarlyStopping
from .models import conditional_tube, crisp_ad, flow_diffusion, normality_geometry, paired_canonical
from .models.dense_ae import DenseAE
from .models.noise_reference import NoiseReferenceAE
from .models import (condition_adapter, masked_band, normal_adapter, reference_bank, switching_tokens,
                     temporal_bank, temporal_corruption, temporal_paradigms, temporal_tokens)
from .models import active_acoustic, operating_state, recording_density, semantic_state, state_paradigms
from .models import intervention_metric, normal_transport, patch_learning, semantic_experts, sequential_bands, transition_density


def fit_model(features, train, validation, config, device, on_epoch=lambda *_: None,
              on_validate=lambda *_: None, on_train=lambda *_: None, domains=None, conditions=None, teacher=None):
    if config["model"]=="normality_geometry":
        return normality_geometry.fit(features,train,validation,config,device)
    if config["model"] == "conditional_tube":
        return conditional_tube.fit(features,train,domains,config,device)
    if config["model"] == "crisp_ad":
        return crisp_ad.fit(features,train,validation,domains,config,device,on_epoch,on_validate,on_train,teacher)
    if config["model"] == "flow_diffusion":
        return flow_diffusion.fit(features,train,validation,config,device,on_epoch,on_validate,on_train)
    if config["model"] == "paired_canonical":
        return paired_canonical.fit(features,train,validation,domains,config,device)
    if config["model"] in patch_learning.MODELS:
        return patch_learning.fit(features, train, validation, domains, config, device, on_epoch, on_validate,
                                  on_train, teacher)
    if config.get("latent_transport"):
        data, transport = normal_transport.fit(features, train, domains, config["seed"], device)
        state, history = fit_model(data, train, validation, {**config, "latent_transport": False}, device,
                                   on_epoch, on_validate, on_train, domains, conditions)
        return {"transport": transport, "model_state": state}, history
    if config["model"] in ("transition_ar", "transition_diffusion"):
        return transition_density.fit(features, train, config, device)
    if config["model"] == "semantic_experts":
        return semantic_experts.fit(features, train, config, device)
    if config["model"] == "sequential_bands":
        return sequential_bands.fit(features, train, domains, config, device)
    if config["model"] == "intervention_metric":
        return intervention_metric.fit(features, train, domains, config, device)
    if config["model"] == "operating_state":
        return operating_state.fit(features, train, conditions, config, device)
    if config["model"] == "recording_density":
        return recording_density.fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train)
    if config["model"] in state_paradigms.MODELS:
        return state_paradigms.fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train)
    if config["model"] == "semantic_state":
        return semantic_state.fit(features, train, validation, domains, config, device, on_epoch, on_validate, on_train)
    if config["model"] == "active_acoustic":
        return active_acoustic.fit(features, train, validation, config, device)
    if config["model"] in reference_bank.MODELS:
        return reference_bank.fit(features, train, domains, config, validation)
    if config["model"] == "masked_band":
        return masked_band.fit(features, train, validation, config, device,
                               on_epoch, on_validate, on_train)
    if config["model"] == "temporal_tokens":
        return temporal_tokens.fit(features, train, validation, config, device,
                                   on_epoch, on_validate, on_train)
    if config["model"] in ("causal_tokens", "token_diffusion"):
        return temporal_paradigms.fit(features, train, validation, config, device,
                                      on_epoch, on_validate, on_train)
    if config["model"] == "switching_tokens":
        return switching_tokens.fit(features, train, validation, config)
    if config["model"] == "temporal_bank":
        return temporal_bank.fit(features, train, validation, domains, config, device)
    if config["model"] == "temporal_corruption":
        return temporal_corruption.fit(features, train, validation, config, device,
                                       on_epoch, on_validate, on_train)
    if config["model"] == "condition_adapter":
        return condition_adapter.fit(features, train, validation, domains, config, device,
                                     on_epoch, on_validate, on_train)
    if config["model"] == "normal_adapter":
        return normal_adapter.fit(features, train, validation, domains, config, device,
                                  on_epoch, on_validate, on_train, conditions=conditions)
    is_temporal = config["model"] == "temporal_ae"
    stats_axes = (0, 2) if is_temporal else 0
    normal = features[train]
    mean = normal.mean(axis=stats_axes, keepdims=is_temporal)
    scale = normal.std(axis=stats_axes, keepdims=is_temporal).clip(min=1e-6)
    normalized = (features - mean) / scale
    state = {"mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale)}
    if config["model"] == "knn":
        state["reference"] = torch.from_numpy(normalized[train])
        return state, []

    torch.manual_seed(config["seed"])
    model = (NoiseReferenceAE(features.shape[-1], config["bottleneck"], config["reference"])
             if is_temporal else DenseAE(features.shape[1], config["bottleneck"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"],
                                                             eta_min=0.02 * config["learning_rate"])
                 if config.get("ae_cosine") else None)
    stopping = EarlyStopping(config)
    train_tensor = torch.from_numpy(normalized[train]).to(device)
    validation_tensor = torch.from_numpy(normalized[validation]).to(device)
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(torch.from_numpy(normalized[train]), batch_size=config["batch_size"],
                        shuffle=True, generator=generator) if not is_temporal else None
    history, best_loss = [], float("inf")
    for epoch in range(1, config["epochs"] + 1):
        on_train(epoch)
        model.train()
        train_loss = torch.zeros((), device=device)
        if is_temporal:
            order = torch.randperm(len(train), generator=generator).to(device)
            batches = (train_tensor[indices] for indices in order.split(config["batch_size"]))
        else:
            batches = (batch.to(device) for batch in loader)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            if is_temporal:
                errors, reference_loss = model.errors(batch)
                loss = errors.mean()
                objective = loss if reference_loss is None else loss + config["reference_weight"] * reference_loss
            else:
                loss = objective = model.scores(batch).mean()
            objective.backward()
            optimizer.step()
            train_loss += loss.detach() * len(batch)
        on_validate(epoch)
        model.eval()
        with torch.no_grad():
            errors = model.errors(validation_tensor)[0] if is_temporal else model.scores(validation_tensor)
            val_loss = errors.mean().item()
        row = {"epoch": epoch, "train_loss": train_loss.item() / len(train),
               "validation_loss": val_loss}
        history.append(row)
        on_epoch(row)
        if val_loss < best_loss:
            best_loss = val_loss
            state.update(best_epoch=epoch, weights={key: value.detach().to("cpu", copy=True)
                                                   for key, value in model.state_dict().items()})
        if stopping.reached(epoch, val_loss):
            break
        if scheduler is not None:
            scheduler.step()
    return state, history
