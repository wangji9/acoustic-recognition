"""Unsupervised Gaussian operating states and normal-state transitions."""

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .reference_bank import unit


def embeddings(features, state):
    return (unit(features) - state["center"]) @ state["axes"].T / state["scale"]


def emissions(values, state):
    delta = values[:, :, None, :] - state["means"]
    distance = (delta ** 2 / state["variances"] + np.log(state["variances"])).mean(axis=-1)
    assignments = distance.argmin(axis=-1)
    score = np.take_along_axis(distance, assignments[..., None], axis=-1).squeeze(-1)
    return assignments, score


def transitions(states, state):
    return -np.log(state["transition"][states[:, :-1], states[:, 1:]])


def fit(features, train, validation, config):
    normal = features[train]
    frames = unit(normal).reshape(-1, normal.shape[-1])
    pca = PCA(n_components=config["components"], svd_solver="randomized", random_state=config["seed"]).fit(frames)
    state = {"center": pca.mean_, "axes": pca.components_,
             "scale": np.sqrt(pca.explained_variance_).clip(min=1e-4)}
    normalized = embeddings(normal, state)
    vectors = normalized.reshape(-1, normalized.shape[-1])
    count = config["operating_states"]
    clusters = KMeans(n_clusters=count, n_init=3, random_state=config["seed"]).fit(vectors)
    state["means"] = clusters.cluster_centers_
    pooled = vectors.var(axis=0)
    state["variances"] = np.stack([0.9 * vectors[clusters.labels_ == i].var(axis=0) + 0.1 * pooled + 1e-5
                                  for i in range(count)])
    groups, _ = emissions(normalized, state)
    transition = np.full((count, count), 1.0, dtype=np.float32)
    np.add.at(transition, (groups[:, :-1], groups[:, 1:]), 1)
    state["transition"] = transition / transition.sum(axis=-1, keepdims=True)
    assignments, distances = emissions(embeddings(features[validation], state), state)
    costs = transitions(assignments, state)
    state.update(emission_center=distances.mean(), emission_scale=max(distances.std(), 1e-6),
                 transition_center=costs.mean(), transition_scale=max(costs.std(), 1e-6))
    return {key: torch.as_tensor(value) for key, value in state.items()}, []


def predict(features, fitted, config):
    state = {key: value.numpy() for key, value in fitted.items()}
    assignments, distance = emissions(embeddings(features, state), state)
    temporal = transitions(assignments, state)
    distance = (distance - state["emission_center"]) / state["emission_scale"]
    temporal = (temporal - state["transition_center"]) / state["transition_scale"]
    return np.sort(distance, axis=1)[:, -2:].mean(axis=1) + config["transition_weight"] * temporal.mean(axis=1)
