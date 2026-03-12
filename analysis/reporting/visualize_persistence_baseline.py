"""Create visual summaries for the persistence baseline results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data import load_flusight_hospital_admissions


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "persistence_baseline"
FIGURES_DIR = RESULTS_DIR / "figures"
SELECTED_LOCATIONS = ["US", "06", "36", "48", "72"]


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    truth = load_flusight_hospital_admissions(ROOT)
    evaluation = pd.read_csv(
        RESULTS_DIR / "evaluation_rows.csv",
        parse_dates=["reference_date", "target_end_date"],
    )
    summary_by_horizon = pd.read_csv(RESULTS_DIR / "summary_by_horizon.csv")

    plot_truth_overview(truth)
    plot_us_forecasts(evaluation)
    plot_horizon_metrics(summary_by_horizon)
    write_visual_summary(evaluation, summary_by_horizon)


def plot_truth_overview(truth: pd.DataFrame) -> None:
    selected = truth[truth["location"].isin(SELECTED_LOCATIONS)].copy()
    fig, axes = plt.subplots(len(SELECTED_LOCATIONS), 1, figsize=(12, 14), sharex=True)
    for ax, location in zip(axes, SELECTED_LOCATIONS):
        frame = selected[selected["location"] == location].sort_values("target_end_date")
        ax.plot(frame["target_end_date"], frame["observation"], color="#1f4e79", linewidth=1.8)
        ax.set_ylabel("Admissions")
        ax.set_title(frame["location_name"].iloc[0], loc="left", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.2, linewidth=0.5)
    axes[-1].set_xlabel("Week ending")
    fig.suptitle("Ground-Truth Weekly Influenza Hospital Admissions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIGURES_DIR / "truth_overview_selected_locations.png", dpi=180)
    plt.close(fig)


def plot_us_forecasts(evaluation: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    us = evaluation[(evaluation["location"] == "US") & (evaluation["split"] == "test")].copy()
    us = us.sort_values(["reference_date", "horizon"])

    for ax, horizon in zip(axes, [0, 3]):
        frame = us[us["horizon"] == horizon].sort_values("target_end_date")
        ax.plot(frame["target_end_date"], frame["observation"], color="#111111", linewidth=2.0, label="Observed")
        ax.plot(frame["target_end_date"], frame["median"], color="#b03a2e", linewidth=1.7, label="Forecast median")
        ax.fill_between(
            frame["target_end_date"],
            frame["quantile_0_1"],
            frame["quantile_0_9"],
            color="#e59866",
            alpha=0.25,
            label="80% interval",
        )
        ax.set_title(f"US Test-Season Forecasts, Horizon {horizon}", loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Admissions")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.legend(loc="upper left")

    axes[-1].set_xlabel("Target end date")
    fig.suptitle("Persistence Baseline vs Ground Truth", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGURES_DIR / "us_test_forecasts_h0_h3.png", dpi=180)
    plt.close(fig)


def plot_horizon_metrics(summary_by_horizon: pd.DataFrame) -> None:
    summary = summary_by_horizon.copy()
    split_order = ["train", "valid", "test"]
    colors = {"train": "#4c78a8", "valid": "#f58518", "test": "#54a24b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for split in split_order:
        frame = summary[summary["split"] == split]
        axes[0].plot(frame["horizon"], frame["wis_mean"], marker="o", linewidth=2, color=colors[split], label=split)
        axes[1].plot(frame["horizon"], frame["mse"], marker="o", linewidth=2, color=colors[split], label=split)

    axes[0].set_title("WIS by Horizon", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_title("MSE by Horizon", loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("WIS")
    axes[1].set_ylabel("MSE")
    for ax in axes:
        ax.set_xlabel("Horizon")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.legend(loc="upper left")

    fig.suptitle("Persistence Baseline Error Growth by Horizon", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES_DIR / "metric_trends_by_horizon.png", dpi=180)
    plt.close(fig)


def write_visual_summary(evaluation: pd.DataFrame, summary_by_horizon: pd.DataFrame) -> None:
    us_test = evaluation[(evaluation["location"] == "US") & (evaluation["split"] == "test")]
    h0 = us_test[us_test["horizon"] == 0]
    h3 = us_test[us_test["horizon"] == 3]
    valid_h0 = summary_by_horizon[
        (summary_by_horizon["split"] == "valid") & (summary_by_horizon["horizon"] == 0)
    ]["wis_mean"].iloc[0]
    valid_h3 = summary_by_horizon[
        (summary_by_horizon["split"] == "valid") & (summary_by_horizon["horizon"] == 3)
    ]["wis_mean"].iloc[0]

    lines = [
        "# Visual Analysis",
        "",
        "## Files",
        "",
        "- `figures/truth_overview_selected_locations.png`: full historical truth for the US, California, New York, Texas, and Puerto Rico.",
        "- `figures/us_test_forecasts_h0_h3.png`: US observed series against persistence median and 80% interval for test-season horizons 0 and 3.",
        "- `figures/metric_trends_by_horizon.png`: WIS and MSE versus horizon for train, validation, and test.",
        "",
        "## Reading Guide",
        "",
        "- The truth overview shows strong seasonality and large cross-location scale differences. The US series has large winter surges; Puerto Rico is much lower-scale and noisier.",
        f"- On the US test overlay, horizon 0 tracks the observed series much more closely than horizon 3. Mean WIS rises from {h0['wis'].mean():.2f} at horizon 0 to {h3['wis'].mean():.2f} at horizon 3.",
        f"- The validation split shows the same pattern: WIS increases from {valid_h0:.2f} at horizon 0 to {valid_h3:.2f} at horizon 3, which is the expected weakness of a pure persistence baseline.",
        "- The 80% interval widens with horizon, but during fast rises or drops the median lags because the model carries forward the last observed level.",
        "",
    ]
    (RESULTS_DIR / "visual_analysis.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
