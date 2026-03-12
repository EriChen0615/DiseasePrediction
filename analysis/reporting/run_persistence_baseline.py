"""Run the first end-to-end persistence baseline evaluation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtesting import RollingBacktestRunner
from data import load_flusight_hospital_admissions
from metrics import mean_squared_error, pearson_correlation, weighted_interval_score
from models import PersistenceBaseline
from splits import DEFAULT_SEASONAL_SPLIT, build_scoring_table, get_reference_dates


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "persistence_baseline"
HORIZONS = [0, 1, 2, 3]
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    truth = load_flusight_hospital_admissions(ROOT)
    reference_dates = get_reference_dates(truth, DEFAULT_SEASONAL_SPLIT, horizons=HORIZONS)
    first_observed_date = truth["target_end_date"].min()
    reference_dates = reference_dates[reference_dates["reference_date"] > first_observed_date].reset_index(drop=True)
    scoring_table = build_scoring_table(truth, reference_dates, horizons=HORIZONS)

    runner = RollingBacktestRunner(truth=truth, scoring_table=scoring_table)
    forecasts = runner.run(PersistenceBaseline())
    evaluation = scoring_table.merge(
        forecasts,
        how="left",
        on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
    )
    evaluation["wis"] = _compute_wis(evaluation)
    evaluation["squared_error"] = (evaluation["observation"] - evaluation["median"]) ** 2

    summary = _build_summary_table(evaluation)
    horizon_summary = _build_horizon_summary_table(evaluation)

    forecasts.to_csv(RESULTS_DIR / "forecasts.csv", index=False)
    evaluation.to_csv(RESULTS_DIR / "evaluation_rows.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)
    horizon_summary.to_csv(RESULTS_DIR / "summary_by_horizon.csv", index=False)
    (RESULTS_DIR / "summary_metrics.md").write_text(_render_markdown(summary, horizon_summary))


def _compute_wis(evaluation: pd.DataFrame) -> pd.Series:
    lower_bounds = {}
    upper_bounds = {}
    for alpha in ALPHAS:
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        lower_bounds[alpha] = evaluation[f"quantile_{_format_quantile_name(lower_q)}"].to_numpy()
        upper_bounds[alpha] = evaluation[f"quantile_{_format_quantile_name(upper_q)}"].to_numpy()
    wis = weighted_interval_score(
        observed=evaluation["observation"].to_numpy(),
        median=evaluation["median"].to_numpy(),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    return pd.Series(wis, index=evaluation.index)


def _build_summary_table(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, frame in evaluation.groupby("split"):
        rows.append(
            {
                "split": split,
                "n_rows": int(len(frame)),
                "wis_mean": float(frame["wis"].mean()),
                "mse": mean_squared_error(frame["observation"], frame["median"]),
                "pearson_corr": pearson_correlation(frame["observation"], frame["median"]),
            }
        )
    rows.append(
        {
            "split": "overall",
            "n_rows": int(len(evaluation)),
            "wis_mean": float(evaluation["wis"].mean()),
            "mse": mean_squared_error(evaluation["observation"], evaluation["median"]),
            "pearson_corr": pearson_correlation(evaluation["observation"], evaluation["median"]),
        }
    )
    return pd.DataFrame(rows)


def _build_horizon_summary_table(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = evaluation.groupby(["split", "horizon"])
    for (split, horizon), frame in grouped:
        rows.append(
            {
                "split": split,
                "horizon": int(horizon),
                "n_rows": int(len(frame)),
                "wis_mean": float(frame["wis"].mean()),
                "mse": mean_squared_error(frame["observation"], frame["median"]),
                "pearson_corr": pearson_correlation(frame["observation"], frame["median"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "horizon"]).reset_index(drop=True)


def _render_markdown(summary: pd.DataFrame, horizon_summary: pd.DataFrame) -> str:
    summary_lines = _frame_to_markdown(summary)
    horizon_lines = _frame_to_markdown(horizon_summary)
    return "\n".join(
        [
            "# Persistence Baseline Summary",
            "",
            "## Overall",
            "",
            summary_lines,
            "",
            "## By Horizon",
            "",
            horizon_lines,
            "",
        ]
    )


def _format_quantile_name(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "_")


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = [str(col) for col in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for record in frame.itertuples(index=False):
        rows.append("| " + " | ".join(str(value) for value in record) + " |")
    return "\n".join([header, separator, *rows])


if __name__ == "__main__":
    main()
