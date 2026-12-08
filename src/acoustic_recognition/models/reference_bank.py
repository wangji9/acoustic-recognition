"""Normal-only prototypes, local-density scoring and shrinkage Gaussian models."""

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


MODELS = {"prototype", "local_knn", "gaussian", "subspace", "gmm"}


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True).clip(min=1e-8)


def angular(queries, references):
    return (1.0 - queries @ references.T).clip(min=0)


def closest(distances, neighbors):
    return np.partition(distances, neighbors - 1, axis=1)[:, :neighbors].mean(axis=1)


def fit(features, train, domains, config):
    method = config["model"]
    data = features[train].reshape(len(train), -1, features.shape[-1])
    source = domains[train] == "source"
    banks = []
    for view in data.transpose(1, 0, 2):
        vectors = unit(view)
        if method == "prototype":
            source_view = vectors[source]
            n = min(config["prototypes"], len(source_view))
            centroids = KMeans(n_clusters=n, n_init=3, random_state=config["seed"]).fit(source_view).cluster_centers_
            bank = {"source": unit(centroids), "target": vectors[~source]}
        elif method == "local_knn":
            neighbors = config["k"]
            bank = {}
            if config.get("whiten"):
                projector = PCA(n_components=min(config["components"], *vectors.shape), svd_solver="randomized",
                                random_state=config["seed"]).fit(vectors)
                scale = np.sqrt(np.maximum(projector.explained_variance_, projector.explained_variance_[0] * 0.01))
                scale = scale.clip(min=1e-6)
                bank.update(center=projector.mean_, axes=projector.components_, scale=scale)
                vectors = unit((vectors - bank["center"]) @ bank["axes"].T / bank["scale"])
            bank["reference"] = vectors
            if config["density_strength"]:
                distances = angular(vectors, vectors)
                np.fill_diagonal(distances, np.inf)
                bank["radii"] = closest(distances, neighbors)
        elif method == "gmm":
            projector = PCA(n_components=min(config["components"], len(vectors) - 1, vectors.shape[-1]),
                            svd_solver="randomized", random_state=config["seed"]).fit(vectors)
            scale = np.sqrt(projector.explained_variance_).clip(min=1e-4)
            projected = projector.transform(vectors) / scale
            mixture = GaussianMixture(n_components=config["mixtures"], covariance_type="diag", n_init=3,
                                      max_iter=300, reg_covar=1e-4, random_state=config["seed"]).fit(projected)
            bank = {"center": projector.mean_, "axes": projector.components_, "scale": scale,
                    "means": mixture.means_, "variances": mixture.covariances_, "log_priors": np.log(mixture.weights_)}
        elif method == "gaussian":
            covariance = LedoitWolf().fit(vectors[source])
            proportion = len(vectors[~source]) / (len(vectors[~source]) + config["prior_strength"])
            target_center = vectors[~source].mean(axis=0) if (~source).any() else covariance.location_
            center = (1 - proportion) * covariance.location_ + proportion * target_center
            bank = {"centers": np.stack([covariance.location_, center]), "precision": covariance.precision_}
        else:
            projector = PCA(n_components=min(config["components"], len(vectors) - 1, vectors.shape[-1]),
                            svd_solver="randomized", random_state=config["seed"]).fit(vectors)
            bank = {"center": projector.mean_, "axes": projector.components_}
        banks.append({key: torch.from_numpy(value) for key, value in bank.items()})
    return {"banks": banks}, []


def score_view(vectors, bank, config):
    method = config["model"]
    if method == "prototype":
        source = angular(vectors, bank["source"]).min(axis=1)
        if not len(bank["target"]):
            return source
        target = angular(vectors, bank["target"]).min(axis=1)
        return np.minimum(source, target)
    if method == "local_knn":
        if "axes" in bank:
            vectors = unit((vectors - bank["center"]) @ bank["axes"].T / bank["scale"])
        distance = angular(vectors, bank["reference"])
        raw = closest(distance, config["k"])
        if "radii" not in bank:
            return raw
        nearest = distance.argmin(axis=1)
        floor = max(float(np.median(bank["radii"])) * 0.25, 1e-6)
        radius = np.maximum(bank["radii"][nearest], floor)
        return raw / np.power(radius, config["density_strength"])
    if method == "gmm":
        projected = (vectors - bank["center"]) @ bank["axes"].T / bank["scale"]
        residual = projected[:, None, :] - bank["means"]
        energy = residual ** 2 / bank["variances"]
        log_density = -0.5 * (energy + np.log(2 * np.pi * bank["variances"])).sum(axis=-1)
        return -logsumexp(log_density + bank["log_priors"], axis=1)
    if method == "gaussian":
        residual = vectors[:, None, :] - bank["centers"]
        distances = np.einsum("ncd,de,nce->nc", residual, bank["precision"], residual, optimize=True)
        return distances.min(axis=1)
    centered = vectors - bank["center"]
    reconstruction = (centered @ bank["axes"].T) @ bank["axes"]
    return np.mean((centered - reconstruction) ** 2, axis=1)


def predict(features, state, config):
    views = features.reshape(len(features), -1, features.shape[-1]).transpose(1, 0, 2)
    scores = np.stack([score_view(unit(view), {key: item.numpy() for key, item in bank.items()}, config)
                       for view, bank in zip(views, state["banks"], strict=True)])
    if config["aggregation"] == "max":
        return scores.max(axis=0)
    if config["aggregation"] == "top_quarter":
        n = max(1, len(scores) // 4)
        return np.sort(scores, axis=0)[-n:].mean(axis=0)
    return scores.mean(axis=0)
