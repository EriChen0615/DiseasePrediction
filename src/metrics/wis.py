"""Interval-based probabilistic metrics used by FluSight."""

from __future__ import annotations

import numpy as np


def interval_score(
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute the interval score for a central (1 - alpha) interval."""

    observed = np.asarray(observed, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    below = np.maximum(lower - observed, 0.0)
    above = np.maximum(observed - upper, 0.0)
    return width + (2.0 / alpha) * below + (2.0 / alpha) * above


def weighted_interval_score(
    observed: np.ndarray,
    median: np.ndarray,
    lower_bounds: dict[float, np.ndarray],
    upper_bounds: dict[float, np.ndarray],
) -> np.ndarray:
    """Compute WIS from a median and multiple central prediction intervals."""

    observed = np.asarray(observed, dtype=float)
    median = np.asarray(median, dtype=float)
    alphas = sorted(lower_bounds.keys())
    total = 0.5 * np.abs(observed - median)
    for alpha in alphas:
        total = total + 0.5 * alpha * interval_score(
            observed=observed,
            lower=lower_bounds[alpha],
            upper=upper_bounds[alpha],
            alpha=alpha,
        )
    return total / (len(alphas) + 0.5)
