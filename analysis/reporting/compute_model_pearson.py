from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path("/extra_data/disease_prediction")
RESULTS_ROOT = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS_ROOT / "model_comparison" / "pearson_correlation"

EXPERIMENTS = {
    "persistence": RESULTS_ROOT / "persistence_baseline" / "evaluation_rows.csv",
    "deepar_selected": RESULTS_ROOT
    / "deepar_hparam_search"
    / "deepar-grid-13-c24-h64-l2-d0p1"
    / "evaluation_rows.csv",
    "tft_baseline": RESULTS_ROOT / "tft_baseline" / "evaluation_rows.csv",
    "tft_no_softplus": RESULTS_ROOT
    / "tft_ablations"
    / "no_softplus_encoder_norm"
    / "evaluation_rows.csv",
    "tft_log1p": RESULTS_ROOT / "tft_ablations" / "log1p_target" / "evaluation_rows.csv",
}


def corr_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: value for col, value in zip(group_cols, keys)}
        row["n"] = len(group)
        row["pearson_corr"] = group["median"].corr(group["observation"], method="pearson")
        row["mean_observation"] = group["observation"].mean()
        row["mean_prediction"] = group["median"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_test_horizon(df: pd.DataFrame) -> None:
    pivot = (
        df[df["split"] == "test"]
        .pivot(index="horizon", columns="experiment", values="pearson_corr")
        .sort_index()
    )
    plt.figure(figsize=(9, 5))
    for experiment in pivot.columns:
        plt.plot(
            pivot.index,
            pivot[experiment],
            marker="o",
            linewidth=2,
            label=experiment,
        )
    plt.xlabel("Horizon")
    plt.ylabel("Pearson correlation")
    plt.title("Median-vs-Observation Correlation By Horizon (Test Split)")
    plt.xticks(sorted(pivot.index))
    plt.ylim(0, 1)
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_horizon_pearson.png", dpi=160)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for experiment, path in EXPERIMENTS.items():
        df = pd.read_csv(path)
        df["experiment"] = experiment
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)

    overall = corr_summary(all_rows, ["experiment"]).sort_values(
        "pearson_corr", ascending=False
    )
    by_split = corr_summary(all_rows, ["experiment", "split"]).sort_values(
        ["split", "pearson_corr"], ascending=[True, False]
    )
    by_split_horizon = corr_summary(
        all_rows, ["experiment", "split", "horizon"]
    ).sort_values(["split", "horizon", "pearson_corr"], ascending=[True, True, False])

    overall.to_csv(OUTPUT_DIR / "pearson_overall.csv", index=False)
    by_split.to_csv(OUTPUT_DIR / "pearson_by_split.csv", index=False)
    by_split_horizon.to_csv(OUTPUT_DIR / "pearson_by_split_horizon.csv", index=False)

    plot_test_horizon(by_split_horizon)

    test_table = (
        by_split[by_split["split"] == "test"]
        .sort_values("pearson_corr", ascending=False)
        .reset_index(drop=True)
    )
    lines = [
        "# Pearson Correlation Comparison",
        "",
        "Pearson correlation is computed between forecast median and observation.",
        "",
        "## Test split ranking",
        "",
    ]
    for _, row in test_table.iterrows():
        lines.append(
            f"- {row['experiment']}: r={row['pearson_corr']:.3f} (n={int(row['n'])})"
        )
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
