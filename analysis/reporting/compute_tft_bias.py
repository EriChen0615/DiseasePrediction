from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path("/extra_data/disease_prediction")
RESULTS_ROOT = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS_ROOT / "tft_ablations" / "bias_comparison"

EXPERIMENTS = {
    "tft_baseline": RESULTS_ROOT / "tft_baseline" / "evaluation_rows.csv",
    "tft_no_softplus": RESULTS_ROOT
    / "tft_ablations"
    / "no_softplus_encoder_norm"
    / "evaluation_rows.csv",
    "tft_log1p": RESULTS_ROOT / "tft_ablations" / "log1p_target" / "evaluation_rows.csv",
}


def summarize_bias(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    frame = df.copy()
    frame["error"] = frame["median"] - frame["observation"]
    frame["positive_obs"] = frame["observation"] > 0
    frame["ratio"] = pd.NA
    positive_mask = frame["positive_obs"]
    frame.loc[positive_mask, "ratio"] = (
        frame.loc[positive_mask, "median"] / frame.loc[positive_mask, "observation"]
    )
    frame["pct_error"] = pd.NA
    frame.loc[positive_mask, "pct_error"] = 100.0 * (
        frame.loc[positive_mask, "error"] / frame.loc[positive_mask, "observation"]
    )

    grouped = frame.groupby(group_cols, dropna=False)
    summary = grouped.agg(
        n=("observation", "size"),
        observation_sum=("observation", "sum"),
        prediction_sum=("median", "sum"),
        mean_observation=("observation", "mean"),
        mean_prediction=("median", "mean"),
        mean_error=("error", "mean"),
        median_error=("error", "median"),
        mean_abs_error=("error", lambda s: s.abs().mean()),
        mean_ratio=("ratio", "mean"),
        median_ratio=("ratio", "median"),
        mean_pct_error=("pct_error", "mean"),
        median_pct_error=("pct_error", "median"),
    ).reset_index()

    summary["aggregate_pct_bias"] = 100.0 * (
        (summary["prediction_sum"] - summary["observation_sum"])
        / summary["observation_sum"].where(summary["observation_sum"] != 0)
    )
    summary["aggregate_ratio"] = (
        summary["prediction_sum"]
        / summary["observation_sum"].where(summary["observation_sum"] != 0)
    )
    return summary


def plot_test_horizon_bias(df: pd.DataFrame) -> None:
    test_df = df[df["split"] == "test"].copy()
    experiments = list(test_df["experiment"].unique())
    horizons = sorted(test_df["horizon"].unique())
    width = 0.25
    x = list(range(len(horizons)))

    plt.figure(figsize=(9, 5))
    for idx, experiment in enumerate(experiments):
        subset = (
            test_df[test_df["experiment"] == experiment]
            .sort_values("horizon")
            .reset_index(drop=True)
        )
        offsets = [pos + (idx - 1) * width for pos in x]
        plt.bar(offsets, subset["aggregate_pct_bias"], width=width, label=experiment)

    plt.axhline(0.0, color="black", linewidth=1)
    plt.xticks(x, [f"h={h}" for h in horizons])
    plt.ylabel("Aggregate percentage bias")
    plt.title("TFT Bias By Horizon (Test Split)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_horizon_bias.png", dpi=160)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for experiment, path in EXPERIMENTS.items():
        df = pd.read_csv(path)
        df["experiment"] = experiment
        frames.append(df)

    all_rows = pd.concat(frames, ignore_index=True)

    overall = summarize_bias(all_rows, ["experiment"])
    by_split = summarize_bias(all_rows, ["experiment", "split"])
    by_split_horizon = summarize_bias(all_rows, ["experiment", "split", "horizon"])

    overall.to_csv(OUTPUT_DIR / "bias_overall.csv", index=False)
    by_split.to_csv(OUTPUT_DIR / "bias_by_split.csv", index=False)
    by_split_horizon.to_csv(OUTPUT_DIR / "bias_by_split_horizon.csv", index=False)

    plot_test_horizon_bias(by_split_horizon)

    summary_lines = [
        "# TFT Bias Comparison",
        "",
        "Bias is computed from the forecast median versus the observed value.",
        "Aggregate percentage bias = 100 * (sum(prediction) - sum(observation)) / sum(observation).",
        "",
        "## Test split aggregate percentage bias by experiment",
        "",
    ]
    test_split = by_split[by_split["split"] == "test"].copy()
    for _, row in test_split.sort_values("aggregate_pct_bias").iterrows():
        summary_lines.append(
            f"- {row['experiment']}: {row['aggregate_pct_bias']:.1f}% "
            f"(aggregate_ratio={row['aggregate_ratio']:.2f}, mean_error={row['mean_error']:.1f})"
        )

    (OUTPUT_DIR / "summary.md").write_text("\n".join(summary_lines) + "\n")


if __name__ == "__main__":
    main()
