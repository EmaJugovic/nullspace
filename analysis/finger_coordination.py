from itertools import combinations

import numpy as np
import pandas as pd


def fit_reference_pca(day_one_angles):
    angles = np.asarray(day_one_angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] < 1:
        raise ValueError("Angles must be a sample-by-joint array")
    angles = angles[np.isfinite(angles).all(axis=1)]
    if len(angles) <= angles.shape[1]:
        raise ValueError("Reference PCA requires more samples than joints")
    reference_mean = angles.mean(axis=0)
    centered = angles - reference_mean
    if not np.any(centered):
        raise ValueError("Reference angles must have non-zero variance")
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values ** 2 / (len(angles) - 1)
    return {
        "mean": reference_mean,
        "components": components,
        "variance_ratio": variance / variance.sum(),
    }


def reference_variance_ratio(angles, reference_pca):
    angles = np.asarray(angles, dtype=float)
    if angles.ndim != 2 or angles.shape[1] != len(reference_pca["mean"]):
        raise ValueError("Joint columns must match the reference PCA")
    angles = angles[np.isfinite(angles).all(axis=1)]
    if len(angles) < 2:
        raise ValueError("At least two finite samples are required")
    scores = (angles - reference_pca["mean"]) @ reference_pca["components"].T
    variance = scores.var(axis=0, ddof=1)
    return variance / variance.sum() if variance.sum() > 0 else np.full(len(variance), np.nan)


def finger_correlations(mcp_angles):
    rows = []
    for first, second in combinations(mcp_angles.columns, 2):
        values = mcp_angles[[first, second]].to_numpy(dtype=float)
        values = values[np.isfinite(values).all(axis=1)]
        correlation = np.nan
        if len(values) >= 3 and np.all(values.std(axis=0) > 0):
            correlation = float(np.corrcoef(values.T)[0, 1])
        rows.append({
            "finger_1": first,
            "finger_2": second,
            "correlation": correlation,
            "n_samples": len(values),
        })
    return pd.DataFrame(rows)


def fisher_z(correlations):
    correlations = np.asarray(correlations, dtype=float)
    if np.any(np.abs(correlations[np.isfinite(correlations)]) > 1):
        raise ValueError("Correlations must lie between minus one and one")
    return np.arctanh(np.clip(correlations, -1 + 1e-12, 1 - 1e-12))
