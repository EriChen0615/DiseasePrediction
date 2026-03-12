from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from metrics import weighted_interval_score


PROJECT_ROOT = Path("/extra_data/disease_prediction")
RESULTS_ROOT = PROJECT_ROOT / "results"
OUTPUT_DIR = RESULTS_ROOT / "model_comparison" / "interpolated_wis"

TARGET_QUANTILES = (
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
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

RUNS = {
    "tft_full_23q": RESULTS_ROOT / "tft_baseline" / "evaluation_rows.csv",
    "tft_3q": RESULTS_ROOT / "tft_ablations" / "q10_q50_q90" / "evaluation_rows.csv",
    "tft_5q": RESULTS_ROOT / "tft_ablations" / "q10_q30_q50_q70_q90" / "evaluation_rows.csv",
}

SPARSE_VIEWS = {
    "full_as_3q": (0.1, 0.5, 0.9),
    "full_as_5q": (0.1, 0.3, 0.5, 0.7, 0.9),
}


def _format_quantile_name(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "_")


def _available_quantiles(df: pd.DataFrame) -> list[float]:
    quantiles = []
    for column in df.columns:
        if not column.startswith("quantile_"):
            continue
        quantiles.append(float(column.removeprefix("quantile_").replace("_", ".")))
    return sorted(quantiles)


def _linear_quantile_interpolation(
    quantile_probs: np.ndarray,
    quantile_values: np.ndarray,
    target_probs: np.ndarray,
) -> np.ndarray:
    quantile_values = np.maximum.accumulate(quantile_values.astype(float))
    quantile_probs = quantile_probs.astype(float)
    target_probs = target_probs.astype(float)

    interpolated = np.interp(target_probs, quantile_probs, quantile_values)

    if len(quantile_probs) >= 2:
        left_mask = target_probs < quantile_probs[0]
        if left_mask.any():
            slope = (quantile_values[1] - quantile_values[0]) / (
                quantile_probs[1] - quantile_probs[0]
            )
            interpolated[left_mask] = quantile_values[0] + slope * (
                target_probs[left_mask] - quantile_probs[0]
            )

        right_mask = target_probs > quantile_probs[-1]
        if right_mask.any():
            slope = (quantile_values[-1] - quantile_values[-2]) / (
                quantile_probs[-1] - quantile_probs[-2]
            )
            interpolated[right_mask] = quantile_values[-1] + slope * (
                target_probs[right_mask] - quantile_probs[-1]
            )

    return np.maximum.accumulate(interpolated)


def _compute_interpolated_wis(df: pd.DataFrame, sparse_quantiles: tuple[float, ...] | None = None) -> pd.DataFrame:
    frame = df.copy()
    available = sparse_quantiles or tuple(_available_quantiles(frame))
    target_probs = np.asarray(TARGET_QUANTILES, dtype=float)
    source_probs = np.asarray(available, dtype=float)

    source_cols = [f"quantile_{_format_quantile_name(q)}" for q in available]
    source_matrix = frame[source_cols].to_numpy(dtype=float)

    interpolated_matrix = np.vstack(
        [
            _linear_quantile_interpolation(source_probs, row, target_probs)
            for row in source_matrix
        ]
    )

    for idx, quantile in enumerate(TARGET_QUANTILES):
        frame[f"interp_quantile_{_format_quantile_name(quantile)}"] = interpolated_matrix[:, idx]

    lower_bounds = {}
    upper_bounds = {}
    for alpha in ALPHAS:
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        lower_bounds[alpha] = frame[f"interp_quantile_{_format_quantile_name(lower_q)}"].to_numpy()
        upper_bounds[alpha] = frame[f"interp_quantile_{_format_quantile_name(upper_q)}"].to_numpy()

    median = frame["interp_quantile_0_5"].to_numpy()
    frame["interpolated_wis"] = weighted_interval_score(
        observed=frame["observation"].to_numpy(),
        median=median,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    return frame


def _summarize(df: pd.DataFrame, metric_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    horizon_rows = []

    for split, frame in df.groupby("split"):
        summary_rows.append(
            {
                "split": split,
                "n_rows": int(len(frame)),
                metric_col: float(frame[metric_col].mean()),
            }
        )
        for horizon, horizon_frame in frame.groupby("horizon"):
            horizon_rows.append(
                {
                    "split": split,
                    "horizon": int(horizon),
                    "n_rows": int(len(horizon_frame)),
                    metric_col: float(horizon_frame[metric_col].mean()),
                }
            )

    summary_rows.append(
        {
            "split": "overall",
            "n_rows": int(len(df)),
            metric_col: float(df[metric_col].mean()),
        }
    )

    return pd.DataFrame(summary_rows), pd.DataFrame(horizon_rows).sort_values(["split", "horizon"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    exact_full = pd.read_csv(RUNS["tft_full_23q"])
    exact_full_summary, exact_full_horizon = _summarize(exact_full, "wis")
    exact_full_summary.to_csv(OUTPUT_DIR / "tft_full_exact_wis_summary.csv", index=False)
    exact_full_horizon.to_csv(OUTPUT_DIR / "tft_full_exact_wis_by_horizon.csv", index=False)

    validation_rows = []
    compare_rows = []

    for name, path in RUNS.items():
        frame = pd.read_csv(path)
        interpolated = _compute_interpolated_wis(frame)
        summary, horizon = _summarize(interpolated, "interpolated_wis")
        summary.to_csv(OUTPUT_DIR / f"{name}_interpolated_wis_summary.csv", index=False)
        horizon.to_csv(OUTPUT_DIR / f"{name}_interpolated_wis_by_horizon.csv", index=False)

        compare_rows.append(
            {
                "run": name,
                **{
                    f"{row['split']}_interpolated_wis": row["interpolated_wis"]
                    for _, row in summary.iterrows()
                },
            }
        )

    for name, sparse_quantiles in SPARSE_VIEWS.items():
        interpolated = _compute_interpolated_wis(exact_full, sparse_quantiles=sparse_quantiles)
        summary, horizon = _summarize(interpolated, "interpolated_wis")
        summary.to_csv(OUTPUT_DIR / f"{name}_interpolated_wis_summary.csv", index=False)
        horizon.to_csv(OUTPUT_DIR / f"{name}_interpolated_wis_by_horizon.csv", index=False)

        merged = exact_full_summary.merge(summary, on="split", suffixes=("_exact", "_interp"))
        merged["abs_diff"] = (merged["wis"] - merged["interpolated_wis"]).abs()
        merged["pct_diff"] = 100.0 * merged["abs_diff"] / merged["wis"]
        merged["view"] = name
        validation_rows.append(merged)

    validation = pd.concat(validation_rows, ignore_index=True)
    validation.to_csv(OUTPUT_DIR / "interpolation_validation_against_full_tft.csv", index=False)
    pd.DataFrame(compare_rows).to_csv(OUTPUT_DIR / "interpolated_wis_comparison.csv", index=False)

    lines = [
        "# Interpolated WIS",
        "",
        "Interpolated WIS uses piecewise-linear interpolation in quantile/CDF space to reconstruct the FluSight quantile grid.",
        "Outside the sparse quantile range, tails are linearly extrapolated from the nearest segment.",
        "",
        "## Validation on full-grid TFT",
        "",
    ]
    for view in ("full_as_3q", "full_as_5q"):
        subset = validation[(validation["view"] == view) & (validation["split"] == "test")]
        if subset.empty:
            continue
        row = subset.iloc[0]
        lines.append(
            f"- {view}: exact test WIS={row['wis']:.1f}, interpolated test WIS={row['interpolated_wis']:.1f}, pct_diff={row['pct_diff']:.1f}%"
        )
    (OUTPUT_DIR / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
