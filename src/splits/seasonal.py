"""Season-based split configuration for FluSight backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

SplitName = Literal["train", "valid", "test"]


@dataclass(frozen=True)
class SeasonalSplit:
    """Calendar boundaries for a fixed season-based evaluation split."""

    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp

    def split_name_for_date(self, value: pd.Timestamp) -> SplitName:
        if value <= self.train_end:
            return "train"
        if self.valid_start <= value <= self.valid_end:
            return "valid"
        if value >= self.test_start:
            return "test"
        raise ValueError(f"Date {value.date()} falls into a split gap.")


DEFAULT_SEASONAL_SPLIT = SeasonalSplit(
    train_end=pd.Timestamp("2024-09-28"),
    valid_start=pd.Timestamp("2024-10-05"),
    valid_end=pd.Timestamp("2025-09-27"),
    test_start=pd.Timestamp("2025-10-04"),
)
