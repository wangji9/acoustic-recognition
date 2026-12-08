"""Score transformations estimated only from held-out normal references."""

import numpy as np
from scipy.special import ndtri


def calibrate(raw, reference, method):
    if method == "zscore":
        center, scale = float(reference.mean()), max(float(reference.std()), 1e-8)
        return (raw - center) / scale, center, scale

    lower, center, upper = np.quantile(reference, (0.25, 0.5, 0.75))
    scale = max(float(upper - lower), 1e-8)
    if method == "iqr":
        return (raw - center) / scale, float(center), scale

    probabilities = np.array([0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    knots, indices = np.unique(np.quantile(reference, probabilities), return_index=True)
    if len(knots) < 2:
        return (raw - center) / scale, float(center), scale
    normal = ndtri(probabilities[indices])
    transformed = np.interp(raw, knots, normal)
    for a, b, sign in ((0, 1, -1), (-1, -2, 1)):
        outside = sign * (raw - knots[a]) > 0
        slope = (normal[a] - normal[b]) / max(abs(knots[a] - knots[b]), 1e-8)
        transformed[outside] = normal[a] + sign * slope * (raw[outside] - knots[a])
    return transformed, float(center), scale
