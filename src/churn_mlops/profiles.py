"""Reference profiles and population stability index (PSI) helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .schema import CATEGORY_VALUES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .utils import utc_now_iso

EDGE_MIN = -1e12
EDGE_MAX = 1e12
PSI_EPSILON = 1e-6


def make_bin_edges(values: Any, n_bins: int = 10) -> list[float]:
    """Build monotonic, JSON-safe quantile bin edges from reference values."""
    series = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    series = series[np.isfinite(series)]
    if series.size == 0:
        return [EDGE_MIN, EDGE_MAX]
    unique = np.unique(series)
    if unique.size == 1:
        value = float(unique[0])
        eps = max(abs(value) * 1e-6, 1e-9)
        return [EDGE_MIN, value - eps, value + eps, EDGE_MAX]
    quantiles = np.quantile(series, np.linspace(0.0, 1.0, int(n_bins) + 1))
    interior = np.unique(quantiles[1:-1])
    interior = interior[np.isfinite(interior)]
    return [EDGE_MIN, *[float(v) for v in interior], EDGE_MAX]


def bin_proportions(values: Any, edges: list[float]) -> np.ndarray:
    """Proportion of finite values falling into each bin defined by ``edges``."""
    series = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    series = series[np.isfinite(series)]
    n_bins = len(edges) - 1
    if series.size == 0:
        return np.zeros(n_bins, dtype=float)
    interior = np.asarray(edges[1:-1], dtype=float)
    # side="right": value == edge starts the next bin, matching [e_i, e_i+1).
    indices = np.searchsorted(interior, series, side="right")
    counts = np.bincount(indices, minlength=n_bins).astype(float)
    return counts / counts.sum()


def psi_from_proportions(
    expected: Any, actual: Any, epsilon: float = PSI_EPSILON
) -> float:
    expected_arr = np.clip(np.asarray(expected, dtype=float), epsilon, None)
    actual_arr = np.clip(np.asarray(actual, dtype=float), epsilon, None)
    return float(np.sum((actual_arr - expected_arr) * np.log(actual_arr / expected_arr)))


def psi_status(psi: float, moderate: float, significant: float) -> str:
    if psi >= significant:
        return "significant"
    if psi >= moderate:
        return "moderate"
    return "stable"


def build_reference_profile(
    frame: pd.DataFrame,
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Summarise the training distribution for later drift comparisons."""
    y = np.asarray(target, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    features: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce")
        edges = make_bin_edges(series, n_bins)
        props = bin_proportions(series, edges)
        valid = series.to_numpy(dtype=float)
        valid = valid[np.isfinite(valid)]
        features[column] = {
            "type": "numeric",
            "bin_edges": edges,
            "proportions": [float(p) for p in props],
            "missing_rate": float(series.isna().mean()),
            "mean": float(valid.mean()) if valid.size else None,
            "std": float(valid.std(ddof=0)) if valid.size else None,
        }
    for column in CATEGORICAL_FEATURES:
        series = frame[column].astype("string")
        counts = series.value_counts(normalize=True)
        categories = list(CATEGORY_VALUES[column])
        for value in counts.index:
            if value not in categories:
                categories.append(str(value))
        features[column] = {
            "type": "categorical",
            "proportions": {str(cat): float(counts.get(cat, 0.0)) for cat in categories},
            "missing_rate": float(series.isna().mean()),
        }
    pred_edges = make_bin_edges(probs, n_bins)
    pred_props = bin_proportions(probs, pred_edges)
    return {
        "created_at": utc_now_iso(),
        "rows": int(len(frame)),
        "n_bins": int(n_bins),
        "target_rate": float(np.mean(y)),
        "features": features,
        "prediction": {
            "bin_edges": pred_edges,
            "proportions": [float(p) for p in pred_props],
            "mean": float(np.mean(probs)),
            "rate_at_threshold": float(np.mean(probs >= threshold)),
        },
    }
