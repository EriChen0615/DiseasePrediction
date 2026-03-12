"""Run a small DeepAR hyperparameter search and aggregate results."""

from __future__ import annotations

import itertools
import os
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASELINE_SCRIPT = ROOT / "analysis" / "reporting" / "run_deepar_baseline.py"
SEARCH_ROOT = ROOT / "results" / "deepar_hparam_search"


GRID = {
    "DEEPAR_CONTEXT_LENGTH": [24, 52],
    "DEEPAR_HIDDEN_SIZE": [40, 64],
    "DEEPAR_NUM_LAYERS": [2, 4, 8],
    "DEEPAR_DROPOUT": [0.1],
    "DEEPAR_LEARNING_RATE": [1e-3, 3e-4],
    "DEEPAR_EMBEDDING_DIM": [12, 24],
}


def main() -> None:
    SEARCH_ROOT.mkdir(parents=True, exist_ok=True)

    keys = list(GRID.keys())
    rows = []
    for idx, values in enumerate(itertools.product(*(GRID[key] for key in keys)), start=1):
        combo = dict(zip(keys, values))
        run_name = _run_name(combo, idx)
        result_dir = SEARCH_ROOT / run_name
        env = os.environ.copy()
        env.update(
            {
                "WANDB_PROJECT": "dpredict",
                "WANDB_RUN_NAME": run_name,
                "DEEPAR_RESULTS_DIR": str(result_dir),
                "PYTHONPATH": str(ROOT / "src"),
            }
        )
        env.update({key: str(value) for key, value in combo.items()})
        subprocess.run(
            ["python", str(BASELINE_SCRIPT)],
            check=True,
            cwd=str(ROOT),
            env=env,
        )
        summary = pd.read_csv(result_dir / "summary_metrics.csv")
        config = pd.read_csv(result_dir / "training_config.csv").iloc[0].to_dict()
        overall = summary[summary["split"] == "overall"].iloc[0].to_dict()
        valid = summary[summary["split"] == "valid"].iloc[0].to_dict()
        test = summary[summary["split"] == "test"].iloc[0].to_dict()
        rows.append(
            {
                "run_name": run_name,
                "result_dir": str(result_dir),
                "context_length": config["context_length"],
                "hidden_size": config["hidden_size"],
                "num_layers": config["num_layers"],
                "dropout": config["dropout"],
                "learning_rate": config["learning_rate"],
                "best_epoch_by_valid_nll": config["best_epoch_by_valid_nll"],
                "best_valid_nll": config["best_valid_nll"],
                "valid_wis": valid["wis_mean"],
                "valid_mse": valid["mse"],
                "test_wis": test["wis_mean"],
                "test_mse": test["mse"],
                "overall_wis": overall["wis_mean"],
                "overall_mse": overall["mse"],
            }
        )

    results = pd.DataFrame(rows).sort_values(["best_valid_nll", "valid_wis"]).reset_index(drop=True)
    results.to_csv(SEARCH_ROOT / "grid_search_summary.csv", index=False)


def _run_name(combo: dict[str, object], idx: int) -> str:
    return (
        f"deepar-grid-{idx:02d}-"
        f"c{combo['DEEPAR_CONTEXT_LENGTH']}-"
        f"h{combo['DEEPAR_HIDDEN_SIZE']}-"
        f"l{combo['DEEPAR_NUM_LAYERS']}-"
        f"d{str(combo['DEEPAR_DROPOUT']).replace('.', 'p')}"
    )


if __name__ == "__main__":
    main()
