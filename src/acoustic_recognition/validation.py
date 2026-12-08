"""Split normal clips before extracting any frame-level features."""

import numpy as np


def holdout(paths, fraction, seed):
    rng = np.random.default_rng(seed)
    domains = np.array([path.name.split("_")[2] for path in paths])
    train, validation = [], []
    for domain in sorted(set(domains)):
        indices = rng.permutation(np.flatnonzero(domains == domain))
        count = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    return sorted(train), sorted(validation)
