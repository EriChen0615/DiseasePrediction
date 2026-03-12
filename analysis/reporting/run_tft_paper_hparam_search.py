"""Run a paper-grounded TFT hyperparameter search and aggregate results."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASELINE_SCRIPT = ROOT / "analysis" / "reporting" / "run_tft_baseline.py"
SEARCH_ROOT = ROOT / "results" / "tft_ablations" / "paper_hparam_search"


PAPER_CONFIGS = [
    {
        "config_name": "electricity_opt",
        "paper_dataset": "Electricity",
        "TFT_HIDDEN_SIZE": 160,
        "TFT_ATTENTION_HEAD_SIZE": 4,
        "TFT_DROPOUT": 0.1,
        "TFT_BATCH_SIZE": 64,
        "TFT_LEARNING_RATE": 1e-3,
        "TFT_GRADIENT_CLIP_VAL": 0.01,
    },
    {
        "config_name": "traffic_opt",
        "paper_dataset": "Traffic",
        "TFT_HIDDEN_SIZE": 320,
        "TFT_ATTENTION_HEAD_SIZE": 4,
        "TFT_DROPOUT": 0.3,
        "TFT_BATCH_SIZE": 128,
        "TFT_LEARNING_RATE": 1e-3,
        "TFT_GRADIENT_CLIP_VAL": 100.0,
    },
    {
        "config_name": "retail_opt",
        "paper_dataset": "Retail",
        "TFT_HIDDEN_SIZE": 240,
        "TFT_ATTENTION_HEAD_SIZE": 4,
        "TFT_DROPOUT": 0.1,
        "TFT_BATCH_SIZE": 128,
        "TFT_LEARNING_RATE": 1e-3,
        "TFT_GRADIENT_CLIP_VAL": 100.0,
    },
    {
        "config_name": "volatility_opt",
        "paper_dataset": "Volatility",
        "TFT_HIDDEN_SIZE": 160,
        "TFT_ATTENTION_HEAD_SIZE": 1,
        "TFT_DROPOUT": 0.3,
        "TFT_BATCH_SIZE": 64,
        "TFT_LEARNING_RATE": 1e-2,
        "TFT_GRADIENT_CLIP_VAL": 0.01,
    },
]


def main() -> None:
    SEARCH_ROOT.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, config in enumerate(PAPER_CONFIGS, start=1):
        run_name = f"tft-paper-{idx:02d}-{config['config_name']}"
        result_dir = SEARCH_ROOT / run_name

        env = os.environ.copy()
        env.update(
            {
                "WANDB_PROJECT": "dpredict",
                "WANDB_RUN_NAME": run_name,
                "TFT_RESULTS_DIR": str(result_dir),
                "PYTHONPATH": str(ROOT / "src"),
                "TFT_MAX_ENCODER_LENGTH": "52",
                "TFT_PREDICTION_LENGTH": "4",
                "TFT_LSTM_LAYERS": "2",
                "TFT_HIDDEN_CONTINUOUS_SIZE": "32",
                "TFT_MAX_EPOCHS": "30",
                "TFT_PATIENCE": "6",
            }
        )
        env.update({key: str(value) for key, value in config.items() if key.startswith("TFT_")})

        subprocess.run(
            ["python", str(BASELINE_SCRIPT)],
            check=True,
            cwd=str(ROOT),
            env=env,
        )

        summary = pd.read_csv(result_dir / "summary_metrics.csv")
        config_row = pd.read_csv(result_dir / "training_config.csv").iloc[0].to_dict()
        overall = summary[summary["split"] == "overall"].iloc[0].to_dict()
        valid = summary[summary["split"] == "valid"].iloc[0].to_dict()
        test = summary[summary["split"] == "test"].iloc[0].to_dict()

        rows.append(
            {
                "run_name": run_name,
                "paper_dataset": config["paper_dataset"],
                "result_dir": str(result_dir),
                "hidden_size": config_row["hidden_size"],
                "attention_head_size": config_row["attention_head_size"],
                "dropout": config_row["dropout"],
                "batch_size": config_row["batch_size"],
                "learning_rate": config_row["learning_rate"],
                "gradient_clip_val": config_row["gradient_clip_val"],
                "best_epoch_by_valid_nll": config_row["best_epoch_by_valid_nll"],
                "best_valid_nll": config_row["best_valid_nll"],
                "valid_wis": valid["wis_mean"],
                "valid_interpolated_wis": valid["interpolated_wis_mean"],
                "valid_mse": valid["mse"],
                "valid_pearson": valid["pearson_corr"],
                "test_wis": test["wis_mean"],
                "test_interpolated_wis": test["interpolated_wis_mean"],
                "test_mse": test["mse"],
                "test_pearson": test["pearson_corr"],
                "overall_wis": overall["wis_mean"],
                "overall_interpolated_wis": overall["interpolated_wis_mean"],
                "overall_mse": overall["mse"],
                "overall_pearson": overall["pearson_corr"],
            }
        )

    results = pd.DataFrame(rows).sort_values(["best_valid_nll", "valid_wis"]).reset_index(drop=True)
    results.to_csv(SEARCH_ROOT / "paper_hparam_search_summary.csv", index=False)
    _write_markdown_summary(results)


def _write_markdown_summary(results: pd.DataFrame) -> None:
    display = results.copy()
    numeric_cols = [
        "hidden_size",
        "attention_head_size",
        "dropout",
        "batch_size",
        "learning_rate",
        "gradient_clip_val",
        "best_valid_nll",
        "valid_wis",
        "valid_mse",
        "valid_pearson",
        "test_wis",
        "test_mse",
        "test_pearson",
    ]
    for column in numeric_cols:
        if column in display.columns:
            display[column] = display[column].map(
                lambda value: f"{value:.4g}" if isinstance(value, (int, float)) else value
            )

    lines = [
        "# TFT Paper Hyperparameter Search",
        "",
        "Candidates are adapted from the optimal TFT configurations reported in Table 1 of the original paper.",
        "FluSight-specific settings were kept fixed: prediction length 4, encoder length 52, LSTM layers 2, hidden continuous size 32.",
        "",
        display.to_csv(index=False),
    ]
    (SEARCH_ROOT / "paper_hparam_search_summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
