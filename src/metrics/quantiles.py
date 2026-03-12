"""Quantile interpolation helpers for sparse probabilistic forecasts."""

from __future__ import annotations

import numpy as np


def linear_quantile_interpolation(
    quantile_probs: np.ndarray,
    quantile_values: np.ndarray,
    target_probs: np.ndarray,
) -> np.ndarray:
    """Interpolate a monotone quantile curve at target probabilities.

    Uses piecewise-linear interpolation in quantile space and linear extrapolation
    beyond the outermost provided quantiles.
    """

    quantile_values = np.maximum.accumulate(np.asarray(quantile_values, dtype=float))
    quantile_probs = np.asarray(quantile_probs, dtype=float)
    target_probs = np.asarray(target_probs, dtype=float)

    interpolated = np.interp(target_probs, quantile_probs, quantile_values)

    if len(quantile_probs) >= 2:
        left_mask = target_probs < quantile_probs[0]
        if left_mask.any():
            slope = (quantile_values[1] - quantile_values[0]) / (
                quantile_probs[1] - quantile_probs[0]
            )
            interpolated[left_mask] = quantile_values[0] + slope * (
                target_probs[left_mask] - quantile_probs[0]
            )

        right_mask = target_probs > quantile_probs[-1]
        if right_mask.any():
            slope = (quantile_values[-1] - quantile_values[-2]) / (
                quantile_probs[-1] - quantile_probs[-2]
            )
            interpolated[right_mask] = quantile_values[-1] + slope * (
                target_probs[right_mask] - quantile_probs[-1]
            )

    return np.maximum.accumulate(interpolated)
