"""Score clips independently of their labels and apply the benchmark protocol."""

import numpy as np
import torch
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

from .models import (condition_adapter, dense_ae, knn, masked_band, normal_adapter, reference_bank, switching_tokens,
                     temporal_bank, temporal_corruption, temporal_paradigms, temporal_tokens)
from .models.noise_reference import NoiseReferenceAE
from .models import conditional_tube, crisp_ad, flow_diffusion, normality_geometry, paired_canonical
from .models import active_acoustic, operating_state, recording_density, semantic_state, state_paradigms


from .models import intervention_metric, normal_transport, patch_learning, semantic_experts, sequential_bands, transition_density


def score_clips(features, state, config, device):
    if config["model"]=="normality_geometry":
        return normality_geometry.predict(features,state,config,device)
    if config["model"] == "conditional_tube":
        return conditional_tube.predict(features,state,config,device)
    if config["model"] == "crisp_ad":
        return crisp_ad.predict(features,state,config,device)
    if config["model"] == "flow_diffusion":
        return flow_diffusion.predict(features,state,config,device)
    if config["model"] == "paired_canonical":
        return paired_canonical.predict(features,state,config,device)
    if config["model"] in patch_learning.MODELS:
        return patch_learning.predict(features, state, config, device)
    if config.get("latent_transport"):
        transport = state["transport"]
        weight = normal_transport.posterior(features, transport)
        inner = {**config, "latent_transport": False}
        source = score_clips(features, state["model_state"], inner, device)
        target = score_clips(features - transport["shift"].numpy(), state["model_state"], inner, device)
        return (1 - weight) * source + weight * target
    if config["model"] in ("transition_ar", "transition_diffusion"):
        return transition_density.predict(features, state, config, device)
    if config["model"] == "semantic_experts":
        return semantic_experts.predict(features, state, config, device)
    if config["model"] == "sequential_bands":
        return sequential_bands.predict(features, state, config, device)
    if config["model"] == "intervention_metric":
        return intervention_metric.predict(features, state, config, device)
    if config["model"] == "operating_state":
        return operating_state.predict(features, state, device)
    if config["model"] == "recording_density":
        return recording_density.predict(features, state, config, device)
    if config["model"] in state_paradigms.MODELS:
        return state_paradigms.predict(features, state, config, device)
    if config["model"] == "semantic_state":
        return semantic_state.predict(features, state, config, device)
    if config["model"] == "active_acoustic":
        return active_acoustic.predict(features, state, config, device)
    if config["model"] in reference_bank.MODELS:
        return reference_bank.predict(features, state, config)
    if config["model"] == "masked_band":
        return masked_band.predict(features, state, config, device)
    if config["model"] == "temporal_tokens":
        return temporal_tokens.predict(features, state, config, device)
    if config["model"] in ("causal_tokens", "token_diffusion"):
        return temporal_paradigms.predict(features, state, config, device)
    if config["model"] == "switching_tokens":
        return switching_tokens.predict(features, state, config)
    if config["model"] == "temporal_bank":
        return temporal_bank.predict(features, state, config, device)
    if config["model"] == "temporal_corruption":
        return temporal_corruption.predict(features, state, config, device)
    if config["model"] == "condition_adapter":
        return condition_adapter.predict(features, state, config, device)
    if config["model"] == "normal_adapter":
        return normal_adapter.predict(features, state, config, device)
    normalized = (features - state["mean"].numpy()) / state["scale"].numpy()
    if config["model"] == "knn":
        return knn.predict(state["reference"].numpy(), normalized, config["k"])
    if config["model"] == "temporal_ae":
        model = NoiseReferenceAE(features.shape[-1], config["bottleneck"], config["reference"]).to(device)
        model.load_state_dict(state["weights"])
        model.eval()
        with torch.inference_mode():
            return model.scores(torch.from_numpy(normalized).to(device)).cpu().numpy()
    model = dense_ae.DenseAE(features.shape[1], config["bottleneck"]).to(device)
    model.load_state_dict(state["weights"])
    return dense_ae.predict(model, normalized, device)


def metrics_for_section(predictions, protocol):
    labels = np.array([row["label"] for row in predictions])
    scores = np.array([row["score"] for row in predictions])
    domains = np.array([row["domain"] for row in predictions])
    metrics = {}
    for domain in ("source", "target"):
        keep = domains == domain
        if protocol == "dcase":
            keep |= labels == 1
        metrics[f"auc_{domain}"] = roc_auc_score(labels[keep], scores[keep])
    metrics["pauc"] = roc_auc_score(labels, scores, max_fpr=0.1)
    return metrics


def summarize(rows):
    names = ("auc_source", "auc_target", "pauc")
    aggregate = {name: float(hmean([row[name] for row in rows])) for name in names}
    aggregate["omega"] = float(hmean([row[name] for row in rows for name in names]))
    return aggregate
