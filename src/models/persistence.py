"""Persistence-style baseline for short-horizon FluSight forecasting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


DEFAULT_QUANTILES = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.975,
    0.99,
)


@dataclass
class PersistenceBaseline:
    """Last-observation baseline with empirical week-to-week noise."""

    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    num_samples: int = 4000
    random_seed: int = 7
    model_name: str = "persistence_baseline"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.random_seed)

    def predict(
        self,
        training_data: pd.DataFrame,
        scoring_rows: pd.DataFrame,
    ) -> pd.DataFrame:
        """Predict quantiles for each scoring row."""

        diff_lookup, global_diffs = _build_diff_lookup(training_data)
        latest_lookup = _build_latest_lookup(training_data)
        predictions = []

        for row in scoring_rows.itertuples(index=False):
            center = latest_lookup[row.location]
            diffs = diff_lookup.get(row.location, global_diffs)
            samples = _simulate_samples(
                center=center,
                diffs=diffs,
                horizon=int(row.horizon),
                num_samples=self.num_samples,
                rng=self._rng,
            )
            quantile_values = np.quantile(samples, self.quantiles)
            quantile_map = {
                f"quantile_{_format_quantile_name(q)}": float(v)
                for q, v in zip(self.quantiles, quantile_values)
            }
            predictions.append(
                {
                    "location": row.location,
                    "location_name": row.location_name,
                    "target_end_date": row.target_end_date,
                    "horizon": int(row.horizon),
                    "split": row.split,
                    "median": float(np.quantile(samples, 0.5)),
                    **quantile_map,
                }
            )

        return pd.DataFrame(predictions)


def _build_latest_lookup(training_data: pd.DataFrame) -> dict[str, float]:
    latest = training_data.sort_values(["location", "target_end_date"]).groupby("location").tail(1)
    return {str(row.location): float(row.observation) for row in latest.itertuples(index=False)}


def _build_diff_lookup(training_data: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    diffs: dict[str, np.ndarray] = {}
    all_diffs: list[np.ndarray] = []
    for location, group in training_data.sort_values("target_end_date").groupby("location"):
        values = group["observation"].to_numpy(dtype=float)
        location_diffs = np.diff(values)
        if len(location_diffs) == 0:
            continue
        diffs[str(location)] = location_diffs
        all_diffs.append(location_diffs)
    global_diffs = np.concatenate(all_diffs) if all_diffs else np.array([0.0])
    return diffs, global_diffs


def _simulate_samples(
    center: float,
    diffs: np.ndarray,
    horizon: int,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    steps = max(horizon + 1, 1)
    draws = rng.choice(diffs, size=(num_samples, steps), replace=True)
    noise = draws.sum(axis=1)
    noise = noise - np.median(noise)
    samples = np.clip(center + noise, a_min=0.0, a_max=None)
    return samples


def _format_quantile_name(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "_")
