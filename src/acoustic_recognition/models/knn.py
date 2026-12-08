import numpy as np
from sklearn.neighbors import NearestNeighbors


def predict(reference, queries, k):
    model = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(reference)
    distances, _ = model.kneighbors(queries)
    return np.mean(distances, axis=1)
