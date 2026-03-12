"""Generic rolling backtest orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


class ForecastModel(Protocol):
    """Interface for models evaluated by the backtest runner."""

    model_name: str

    def predict(
        self,
        training_data: pd.DataFrame,
        scoring_rows: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return one row per scoring target with forecast outputs."""


@dataclass
class RollingBacktestRunner:
    """Apply a forecasting model across a precomputed scoring table."""

    truth: pd.DataFrame
    scoring_table: pd.DataFrame

    def run(self, model: ForecastModel) -> pd.DataFrame:
        """Run one model over all reference dates in the scoring table."""

        forecasts: list[pd.DataFrame] = []
        for reference_date, scoring_rows in self.scoring_table.groupby("reference_date"):
            training_data = self.truth[self.truth["target_end_date"] < reference_date]
            prediction = model.predict(
                training_data=training_data.reset_index(drop=True),
                scoring_rows=scoring_rows.reset_index(drop=True),
            )
            prediction["reference_date"] = reference_date
            prediction["model_name"] = model.model_name
            forecasts.append(prediction)
        if not forecasts:
            return pd.DataFrame()
        return pd.concat(forecasts, ignore_index=True)
