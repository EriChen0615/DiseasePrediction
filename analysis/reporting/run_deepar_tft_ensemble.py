"""Tune and evaluate a horizon-wise DeepAR/TFT ensemble."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import mean_squared_error, pearson_correlation, weighted_interval_score


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "deepar_tft_ensemble"
DEEPAR_DIR = ROOT / "results" / "deepar_hparam_search" / "deepar-grid-13-c24-h64-l2-d0p1"
TFT_DIR = (
    ROOT
    / "results"
    / "tft_ablations"
    / "paper_hparam_search"
    / "tft-paper-01-electricity_opt"
)
HORIZONS = [0, 1, 2, 3]
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WEIGHT_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    deepar = _read_forecast_frame(DEEPAR_DIR / "forecasts.csv")
    tft = _read_forecast_frame(TFT_DIR / "forecasts.csv")
    truth = _read_forecast_frame(DEEPAR_DIR / "evaluation_rows.csv")[
        ["reference_date", "target_end_date", "location", "location_name", "horizon", "split", "observation"]
    ]

    weights, search_table = tune_horizon_weights(deepar, tft, truth)
    ensemble = build_ensemble_forecasts(deepar, tft, weights)
    evaluation = truth.merge(
        ensemble,
        how="inner",
        on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
    )
    evaluation["wis"] = _compute_wis(evaluation)
    evaluation["squared_error"] = (evaluation["observation"] - evaluation["median"]) ** 2

    summary = _build_summary_table(evaluation)
    horizon_summary = _build_horizon_summary_table(evaluation)

    pd.DataFrame(weights).to_csv(RESULTS_DIR / "tuned_weights.csv", index=False)
    search_table.to_csv(RESULTS_DIR / "weight_search_table.csv", index=False)
    ensemble.to_csv(RESULTS_DIR / "forecasts.csv", index=False)
    evaluation.to_csv(RESULTS_DIR / "evaluation_rows.csv", index=False)
    summary.to_csv(RESULTS_DIR / "summary_metrics.csv", index=False)
    horizon_summary.to_csv(RESULTS_DIR / "summary_by_horizon.csv", index=False)
    _plot_weights(pd.DataFrame(weights), RESULTS_DIR)
    _plot_forecast_overview(evaluation, RESULTS_DIR)
    _plot_metric_trends(horizon_summary, RESULTS_DIR)
    _write_summary_markdown(summary, horizon_summary, pd.DataFrame(weights), RESULTS_DIR)


def tune_horizon_weights(
    deepar: pd.DataFrame,
    tft: pd.DataFrame,
    truth: pd.DataFrame,
) -> tuple[list[dict[str, float]], pd.DataFrame]:
    rows = []
    selected = []
    for horizon in HORIZONS:
        deepar_h = deepar[(deepar["split"] == "valid") & (deepar["horizon"] == horizon)].copy()
        tft_h = tft[(tft["split"] == "valid") & (tft["horizon"] == horizon)].copy()
        valid_truth = truth[(truth["split"] == "valid") & (truth["horizon"] == horizon)].copy()
        merged = deepar_h.merge(
            tft_h,
            on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
            suffixes=("_deepar", "_tft"),
        ).merge(
            valid_truth,
            on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
        )

        best_weight = None
        best_wis = None
        for weight in WEIGHT_GRID:
            candidate = _blend_frame(merged, weight)
            wis = _compute_wis(candidate).mean()
            rows.append(
                {
                    "horizon": horizon,
                    "deepar_weight": float(weight),
                    "tft_weight": float(1.0 - weight),
                    "valid_wis": float(wis),
                }
            )
            if best_wis is None or wis < best_wis:
                best_wis = float(wis)
                best_weight = float(weight)

        selected.append(
            {
                "horizon": horizon,
                "deepar_weight": best_weight,
                "tft_weight": float(1.0 - best_weight),
                "best_valid_wis": best_wis,
            }
        )

    return selected, pd.DataFrame(rows)


def build_ensemble_forecasts(
    deepar: pd.DataFrame,
    tft: pd.DataFrame,
    weights: list[dict[str, float]],
) -> pd.DataFrame:
    merged = deepar.merge(
        tft,
        on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
        suffixes=("_deepar", "_tft"),
    )
    weight_frame = pd.DataFrame(weights)
    merged = merged.merge(weight_frame[["horizon", "deepar_weight"]], on="horizon", how="left")
    ensemble = _blend_frame(merged, weight_column="deepar_weight")
    return ensemble


def _blend_frame(frame: pd.DataFrame, weight: float | None = None, weight_column: str | None = None) -> pd.DataFrame:
    if weight_column is not None:
        w = frame[weight_column].to_numpy(dtype=float)
    elif weight is not None:
        w = np.full(len(frame), weight, dtype=float)
    else:
        raise ValueError("Either weight or weight_column must be provided.")

    base_cols = ["reference_date", "target_end_date", "location", "location_name", "horizon", "split"]
    output = frame[base_cols].copy()
    quantile_cols = ["median"] + sorted(
        {
            column.removesuffix("_deepar")
            for column in frame.columns
            if column.endswith("_deepar") and (column.startswith("quantile_") or column == "median")
        }
    )
    if "median" in quantile_cols:
        quantile_cols = ["median"] + [col for col in quantile_cols if col != "median"]

    for column in quantile_cols:
        output[column] = (
            w * frame[f"{column}_deepar"].to_numpy(dtype=float)
            + (1.0 - w) * frame[f"{column}_tft"].to_numpy(dtype=float)
        )
    if "observation" in frame.columns:
        output["observation"] = frame["observation"].to_numpy(dtype=float)
    return output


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
    for (split, horizon), frame in evaluation.groupby(["split", "horizon"]):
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


def _plot_weights(weights: pd.DataFrame, results_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(weights["horizon"] - 0.15, weights["deepar_weight"], width=0.3, label="DeepAR")
    ax.bar(weights["horizon"] + 0.15, weights["tft_weight"], width=0.3, label="TFT")
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Weight")
    ax.set_title("Tuned Ensemble Weights", loc="left", fontweight="bold")
    ax.set_xticks(HORIZONS)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2, linewidth=0.5, axis="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(results_dir / "tuned_weights.png", dpi=180)
    plt.close(fig)


def _plot_forecast_overview(evaluation: pd.DataFrame, results_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    us = evaluation[(evaluation["location"] == "US") & (evaluation["split"] == "test")].copy()
    for ax, horizon in zip(axes, [0, 3]):
        frame = us[us["horizon"] == horizon].sort_values("target_end_date")
        ax.plot(frame["target_end_date"], frame["observation"], color="#111111", linewidth=2.0, label="Observed")
        ax.plot(frame["target_end_date"], frame["median"], color="#7a3b8f", linewidth=1.8, label="Ensemble median")
        ax.fill_between(
            frame["target_end_date"],
            frame["quantile_0_1"],
            frame["quantile_0_9"],
            color="#b57ac6",
            alpha=0.25,
            label="80% interval",
        )
        ax.set_title(f"US Test Forecasts, Horizon {horizon}", loc="left", fontweight="bold")
        ax.set_ylabel("Admissions")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.legend(loc="upper left")
    axes[-1].set_xlabel("Target end date")
    fig.tight_layout()
    fig.savefig(results_dir / "forecast_overview_us.png", dpi=180)
    plt.close(fig)


def _plot_metric_trends(horizon_summary: pd.DataFrame, results_dir: Path) -> None:
    colors = {"train": "#4c78a8", "valid": "#f58518", "test": "#54a24b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for split, frame in horizon_summary.groupby("split"):
        axes[0].plot(frame["horizon"], frame["wis_mean"], marker="o", linewidth=2, color=colors[split], label=split)
        axes[1].plot(frame["horizon"], frame["mse"], marker="o", linewidth=2, color=colors[split], label=split)
    axes[0].set_title("WIS by Horizon", loc="left", fontweight="bold")
    axes[1].set_title("MSE by Horizon", loc="left", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Horizon")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("WIS")
    axes[1].set_ylabel("MSE")
    fig.tight_layout()
    fig.savefig(results_dir / "metric_trends.png", dpi=180)
    plt.close(fig)


def _write_summary_markdown(
    summary: pd.DataFrame,
    horizon_summary: pd.DataFrame,
    weights: pd.DataFrame,
    results_dir: Path,
) -> None:
    lines = [
        "# DeepAR + TFT Ensemble Summary",
        "",
        "## Tuned Weights",
        "",
        weights.to_csv(index=False),
        "",
        "## Summary Metrics",
        "",
        summary.to_csv(index=False),
        "",
        "## Horizon Metrics",
        "",
        horizon_summary.to_csv(index=False),
    ]
    (results_dir / "summary.md").write_text("\n".join(lines))


def _format_quantile_name(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "_")


def _read_forecast_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={
            "reference_date": "string",
            "target_end_date": "string",
            "location": "string",
            "location_name": "string",
            "split": "string",
        },
        low_memory=False,
    )


if __name__ == "__main__":
    main()
