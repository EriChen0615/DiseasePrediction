"""Shape-oriented forecast metrics."""

from __future__ import annotations

import pandas as pd


def pearson_correlation(observed: pd.Series, predicted: pd.Series) -> float:
    """Return Pearson correlation between observed and predicted values."""
    return float(pd.Series(observed).corr(pd.Series(predicted), method="pearson"))
