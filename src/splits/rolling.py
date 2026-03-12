"""Rolling-origin split helpers for weekly forecast evaluation."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from .seasonal import SeasonalSplit


def get_reference_dates(
    truth: pd.DataFrame,
    split: SeasonalSplit,
    horizons: Iterable[int],
) -> pd.DataFrame:
    """Return reference dates with split labels and horizon availability counts."""

    horizons = sorted(set(int(h) for h in horizons))
    observed_dates = set(pd.to_datetime(truth["target_end_date"]).unique())
    rows = []
    for ref_date in sorted(observed_dates):
        available_horizons = sum(
            (ref_date + pd.Timedelta(days=7 * horizon)) in observed_dates
            for horizon in horizons
        )
        rows.append(
            {
                "reference_date": ref_date,
                "split": split.split_name_for_date(ref_date),
                "available_horizons": available_horizons,
            }
        )
    return pd.DataFrame(rows).sort_values("reference_date").reset_index(drop=True)


def build_scoring_table(
    truth: pd.DataFrame,
    reference_dates: pd.DataFrame,
    horizons: Iterable[int],
) -> pd.DataFrame:
    """Expand reference dates into scorable reference-date/location/horizon rows."""

    horizons = sorted(set(int(h) for h in horizons))
    locations = truth[["location", "location_name"]].drop_duplicates()
    truth_index = truth[["target_end_date", "location", "observation"]].rename(
        columns={"target_end_date": "scoring_date"}
    )
    rows = []
    for ref in reference_dates.itertuples(index=False):
        for horizon in horizons:
            target_end_date = ref.reference_date + pd.Timedelta(days=7 * horizon)
            for location in locations.itertuples(index=False):
                rows.append(
                    {
                        "reference_date": ref.reference_date,
                        "target_end_date": target_end_date,
                        "location": location.location,
                        "location_name": location.location_name,
                        "horizon": horizon,
                        "split": ref.split,
                    }
                )
    scoring = pd.DataFrame(rows)
    scoring = scoring.merge(
        truth_index,
        how="left",
        left_on=["target_end_date", "location"],
        right_on=["scoring_date", "location"],
    ).drop(columns=["scoring_date"])
    return scoring.dropna(subset=["observation"]).reset_index(drop=True)
