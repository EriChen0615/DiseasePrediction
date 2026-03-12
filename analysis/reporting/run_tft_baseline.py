"""Train and evaluate a TFT baseline with PyTorch Forecasting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb

from data import build_tft_frame, build_tft_prediction_frame
from metrics import (
    linear_quantile_interpolation,
    mean_squared_error,
    pearson_correlation,
    weighted_interval_score,
)
from splits import DEFAULT_SEASONAL_SPLIT, build_scoring_table, get_reference_dates


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = ROOT / "results" / "tft_baseline"
HORIZONS = [0, 1, 2, 3]
DEFAULT_QUANTILES = [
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
]
FLUSIGHT_QUANTILES = tuple(DEFAULT_QUANTILES)
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@dataclass(frozen=True)
class TFTTrainingConfig:
    max_encoder_length: int = 52
    prediction_length: int = 4
    hidden_size: int = 64
    lstm_layers: int = 2
    attention_head_size: int = 4
    hidden_continuous_size: int = 32
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 30
    patience: int = 6
    gradient_clip_val: float = 0.1
    random_seed: int = 7
    require_gpu: bool = True
    target_column: str = "observation"
    target_transformation: str = "softplus"
    quantiles: tuple[float, ...] = tuple(DEFAULT_QUANTILES)
    skip_train: bool = False
    checkpoint_path: str = ""
    wandb_project: str = "dpredict"
    wandb_run_name: str = ""
    wandb_mode: str = "online"


def _default_run_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"tft-hosp-h4-e52-h64-a4-l2-{timestamp}"


def _get_results_dir() -> Path:
    value = os.environ.get("TFT_RESULTS_DIR")
    return Path(value) if value else DEFAULT_RESULTS_DIR


def _config_from_env() -> TFTTrainingConfig:
    base = TFTTrainingConfig()
    env = os.environ
    values = {
        "max_encoder_length": int(env.get("TFT_MAX_ENCODER_LENGTH", base.max_encoder_length)),
        "prediction_length": int(env.get("TFT_PREDICTION_LENGTH", base.prediction_length)),
        "hidden_size": int(env.get("TFT_HIDDEN_SIZE", base.hidden_size)),
        "lstm_layers": int(env.get("TFT_LSTM_LAYERS", base.lstm_layers)),
        "attention_head_size": int(env.get("TFT_ATTENTION_HEAD_SIZE", base.attention_head_size)),
        "hidden_continuous_size": int(env.get("TFT_HIDDEN_CONTINUOUS_SIZE", base.hidden_continuous_size)),
        "dropout": float(env.get("TFT_DROPOUT", base.dropout)),
        "learning_rate": float(env.get("TFT_LEARNING_RATE", base.learning_rate)),
        "batch_size": int(env.get("TFT_BATCH_SIZE", base.batch_size)),
        "max_epochs": int(env.get("TFT_MAX_EPOCHS", base.max_epochs)),
        "patience": int(env.get("TFT_PATIENCE", base.patience)),
        "gradient_clip_val": float(env.get("TFT_GRADIENT_CLIP_VAL", base.gradient_clip_val)),
        "random_seed": int(env.get("TFT_RANDOM_SEED", base.random_seed)),
        "require_gpu": env.get("TFT_REQUIRE_GPU", "1") != "0",
        "target_column": env.get("TFT_TARGET_COLUMN", base.target_column),
        "target_transformation": env.get("TFT_TARGET_TRANSFORMATION", base.target_transformation),
        "skip_train": env.get("TFT_SKIP_TRAIN", "0") == "1",
        "checkpoint_path": env.get("TFT_CHECKPOINT_PATH", ""),
        "wandb_project": env.get("WANDB_PROJECT", base.wandb_project),
        "wandb_run_name": env.get("WANDB_RUN_NAME", ""),
        "wandb_mode": env.get("WANDB_MODE", base.wandb_mode),
    }
    cfg = replace(base, **values)
    quantile_text = env.get("TFT_QUANTILES", "")
    if quantile_text:
        quantiles = tuple(sorted(float(value.strip()) for value in quantile_text.split(",") if value.strip()))
        cfg = replace(cfg, quantiles=quantiles)
    if cfg.target_transformation.lower() in {"none", "", "identity"}:
        cfg = replace(cfg, target_transformation="")
    if not cfg.wandb_run_name:
        cfg = replace(cfg, wandb_run_name=_default_run_name())
    return cfg


def main() -> None:
    try:
        from lightning.pytorch import Trainer, seed_everything
        from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
        from lightning.pytorch.loggers import CSVLogger, WandbLogger
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.data import EncoderNormalizer
        from pytorch_forecasting.metrics import QuantileLoss
    except ImportError as exc:  # pragma: no cover - dependency check
        raise RuntimeError(
            "PyTorch Forecasting dependencies are missing. Install requirements-train.txt first."
        ) from exc

    cfg = _config_from_env()
    results_dir = _get_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names, but StandardScaler was fitted with feature names",
    )

    seed_everything(cfg.random_seed, workers=True)
    torch.set_float32_matmul_precision("high")

    if cfg.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TFT training, but no GPU is available to PyTorch.")
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    tft_frame = build_tft_frame(ROOT)
    reference_dates = get_reference_dates(tft_frame, DEFAULT_SEASONAL_SPLIT, horizons=HORIZONS)
    scoring_table = build_scoring_table(tft_frame, reference_dates, horizons=HORIZONS)
    train_dataset, valid_dataset = _build_training_datasets(
        tft_frame=tft_frame,
        cfg=cfg,
        dataset_cls=TimeSeriesDataSet,
        encoder_normalizer_cls=EncoderNormalizer,
    )
    train_loader = train_dataset.to_dataloader(train=True, batch_size=cfg.batch_size, num_workers=0)
    valid_loader = valid_dataset.to_dataloader(train=False, batch_size=cfg.batch_size, num_workers=0)

    training_meta = dict(asdict(cfg))
    training_meta["accelerator"] = accelerator
    training_meta["num_locations"] = int(tft_frame["location"].nunique())
    training_meta["train_rows"] = int(len(train_dataset))
    training_meta["valid_rows"] = int(len(valid_dataset))

    wandb_logger = WandbLogger(
        project=cfg.wandb_project,
        name=cfg.wandb_run_name,
        save_dir=str(results_dir),
        mode=cfg.wandb_mode,
        log_model=False,
    )
    csv_logger = CSVLogger(save_dir=str(results_dir / "csv_logs"), name="tft")

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(results_dir / "checkpoints"),
        filename="best_nll",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    trainer = Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=cfg.max_epochs,
        gradient_clip_val=cfg.gradient_clip_val,
        logger=[wandb_logger, csv_logger],
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=cfg.patience, mode="min"),
            checkpoint_callback,
            TQDMProgressBar(refresh_rate=1),
        ],
        enable_model_summary=True,
        deterministic=False,
        default_root_dir=str(results_dir),
    )

    if cfg.skip_train:
        best_checkpoint = cfg.checkpoint_path or str(results_dir / "checkpoints" / "best_nll.ckpt")
        if not Path(best_checkpoint).exists():
            raise FileNotFoundError(f"TFT checkpoint not found: {best_checkpoint}")
        best_model = TemporalFusionTransformer.load_from_checkpoint(best_checkpoint)
    else:
        model = TemporalFusionTransformer.from_dataset(
            train_dataset,
            learning_rate=cfg.learning_rate,
            hidden_size=cfg.hidden_size,
            attention_head_size=cfg.attention_head_size,
            dropout=cfg.dropout,
            hidden_continuous_size=cfg.hidden_continuous_size,
            lstm_layers=cfg.lstm_layers,
            loss=QuantileLoss(quantiles=list(cfg.quantiles)),
            log_interval=10,
            reduce_on_plateau_patience=2,
        )

        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=valid_loader)
        best_checkpoint = checkpoint_callback.best_model_path
        best_model = TemporalFusionTransformer.load_from_checkpoint(best_checkpoint)

    predict_frame, predict_meta = build_tft_prediction_frame(
        tft_frame=tft_frame,
        scoring_table=scoring_table,
        encoder_length=cfg.max_encoder_length,
        prediction_length=cfg.prediction_length,
    )
    predict_dataset = TimeSeriesDataSet.from_dataset(
        train_dataset,
        predict_frame,
        predict=True,
        stop_randomization=True,
    )
    predict_loader = predict_dataset.to_dataloader(train=False, batch_size=cfg.batch_size, num_workers=0)
    raw_predictions = best_model.predict(
        predict_loader,
        mode="quantiles",
        return_index=True,
        trainer_kwargs={"accelerator": accelerator, "devices": 1},
    )
    quantiles, prediction_index = _extract_prediction_outputs(raw_predictions)
    forecasts = _build_forecast_frame(
        quantiles,
        prediction_index,
        predict_meta,
        cfg.target_column,
        cfg.quantiles,
    )

    evaluation = scoring_table.merge(
        forecasts,
        how="inner",
        on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
    )
    evaluation["wis"] = _compute_wis(evaluation, cfg.quantiles)
    evaluation["interpolated_wis"] = _compute_interpolated_wis(evaluation, cfg.quantiles)
    evaluation["squared_error"] = (evaluation["observation"] - evaluation["median"]) ** 2

    summary = _build_summary_table(evaluation)
    horizon_summary = _build_horizon_summary_table(evaluation)
    history = _load_training_history(_resolve_csv_log_dir(results_dir, csv_logger.log_dir))

    training_meta["best_checkpoint"] = best_checkpoint
    training_meta["best_epoch_by_valid_nll"] = (
        int(history.loc[history["val_loss"].idxmin(), "epoch"]) if not history.empty and history["val_loss"].notna().any() else -1
    )
    training_meta["best_valid_nll"] = (
        float(history["val_loss"].min()) if not history.empty and history["val_loss"].notna().any() else float("nan")
    )

    history.to_csv(results_dir / "training_history.csv", index=False)
    pd.DataFrame([training_meta]).to_csv(results_dir / "training_config.csv", index=False)
    forecasts.to_csv(results_dir / "forecasts.csv", index=False)
    evaluation.to_csv(results_dir / "evaluation_rows.csv", index=False)
    summary.to_csv(results_dir / "summary_metrics.csv", index=False)
    horizon_summary.to_csv(results_dir / "summary_by_horizon.csv", index=False)
    _plot_training_history(history, results_dir)
    _plot_forecast_overview(evaluation, results_dir)
    _plot_metric_trends(horizon_summary, results_dir)
    _write_summary_markdown(summary, horizon_summary, training_meta, results_dir)

    if wandb.run is not None:
        wandb.log(
            {
                "final/overall_wis": float(summary.loc[summary["split"] == "overall", "wis_mean"].iloc[0]),
                "final/overall_interpolated_wis": float(
                    summary.loc[summary["split"] == "overall", "interpolated_wis_mean"].iloc[0]
                ),
                "final/overall_mse": float(summary.loc[summary["split"] == "overall", "mse"].iloc[0]),
                "final/overall_pearson": float(summary.loc[summary["split"] == "overall", "pearson_corr"].iloc[0]),
                "final/valid_wis": float(summary.loc[summary["split"] == "valid", "wis_mean"].iloc[0]),
                "final/valid_interpolated_wis": float(
                    summary.loc[summary["split"] == "valid", "interpolated_wis_mean"].iloc[0]
                ),
                "final/test_wis": float(summary.loc[summary["split"] == "test", "wis_mean"].iloc[0]),
                "final/test_interpolated_wis": float(
                    summary.loc[summary["split"] == "test", "interpolated_wis_mean"].iloc[0]
                ),
                "final/test_pearson": float(summary.loc[summary["split"] == "test", "pearson_corr"].iloc[0]),
            }
        )
        wandb.finish()


def _build_training_datasets(
    tft_frame: pd.DataFrame,
    cfg: TFTTrainingConfig,
    dataset_cls: type,
    encoder_normalizer_cls: type,
):
    valid_start_idx = _time_idx_for_date(tft_frame, DEFAULT_SEASONAL_SPLIT.valid_start)

    normalizer = (
        encoder_normalizer_cls(transformation=cfg.target_transformation)
        if cfg.target_transformation
        else encoder_normalizer_cls()
    )
    base_kwargs = {
        "time_idx": "time_idx",
        "target": cfg.target_column,
        "group_ids": ["series_key"],
        "min_encoder_length": cfg.max_encoder_length,
        "max_encoder_length": cfg.max_encoder_length,
        "min_prediction_length": cfg.prediction_length,
        "max_prediction_length": cfg.prediction_length,
        "static_categoricals": ["location"],
        "static_reals": ["log_population"],
        "time_varying_known_categoricals": ["month", "weekofyear"],
        "time_varying_known_reals": ["time_idx", "week_sin", "week_cos", "month_sin", "month_cos", "is_flu_season"],
        "time_varying_unknown_reals": [cfg.target_column],
        "target_normalizer": normalizer,
        "add_relative_time_idx": True,
        "add_target_scales": True,
        "add_encoder_length": True,
        "allow_missing_timesteps": True,
    }

    train_frame = tft_frame[tft_frame["target_end_date"] <= DEFAULT_SEASONAL_SPLIT.train_end].copy()
    valid_frame = tft_frame[tft_frame["target_end_date"] <= DEFAULT_SEASONAL_SPLIT.valid_end].copy()

    train_dataset = dataset_cls(
        train_frame,
        min_prediction_idx=cfg.max_encoder_length,
        **base_kwargs,
    )
    valid_dataset = dataset_cls.from_dataset(
        train_dataset,
        valid_frame,
        min_prediction_idx=valid_start_idx,
        stop_randomization=True,
        predict=False,
    )
    return train_dataset, valid_dataset


def _extract_prediction_outputs(raw_predictions: object) -> tuple[np.ndarray, pd.DataFrame]:
    if hasattr(raw_predictions, "output") and hasattr(raw_predictions, "index"):
        output = raw_predictions.output
        index = raw_predictions.index
    elif isinstance(raw_predictions, tuple) and len(raw_predictions) >= 2:
        output, index = raw_predictions[0], raw_predictions[1]
    else:
        raise TypeError("Unexpected predict() return type from PyTorch Forecasting.")

    if torch.is_tensor(output):
        quantiles = output.detach().cpu().numpy()
    else:
        quantiles = np.asarray(output)
    if not isinstance(index, pd.DataFrame):
        index = pd.DataFrame(index)
    return np.sort(quantiles, axis=-1), index.copy()


def _build_forecast_frame(
    quantiles: np.ndarray,
    prediction_index: pd.DataFrame,
    predict_meta: pd.DataFrame,
    target_column: str,
    quantile_levels: tuple[float, ...],
) -> pd.DataFrame:
    meta = predict_meta.copy()
    meta["series_key"] = meta["series_key"].astype(str)
    index = prediction_index.copy()
    if "series_key" not in index.columns:
        possible = [column for column in index.columns if "series_key" in column or column == "group_id"]
        if not possible:
            raise KeyError("Prediction index does not contain series_key information.")
        index = index.rename(columns={possible[0]: "series_key"})
    index["series_key"] = index["series_key"].astype(str)
    merged = index.merge(meta, how="left", on="series_key", validate="many_to_one")

    median_idx = quantile_levels.index(0.5)
    rows = []
    for row_idx, info in merged.iterrows():
        for horizon in HORIZONS:
            reference_date = pd.Timestamp(info["reference_date"])
            median_value = float(quantiles[row_idx, horizon, median_idx])
            if target_column == "observation_log1p":
                median_value = float(np.expm1(median_value))
            row = {
                "reference_date": reference_date,
                "target_end_date": reference_date + pd.Timedelta(days=7 * horizon),
                "location": info["location"],
                "location_name": info["location_name"],
                "horizon": horizon,
                "split": info["split"],
                "median": max(0.0, median_value),
            }
            for q_idx, quantile in enumerate(quantile_levels):
                value = float(quantiles[row_idx, horizon, q_idx])
                if target_column == "observation_log1p":
                    value = float(np.expm1(value))
                row[f"quantile_{_format_quantile_name(quantile)}"] = max(0.0, value)
            rows.append(row)
    return pd.DataFrame(rows)


def _load_training_history(log_dir: str | Path) -> pd.DataFrame:
    metrics_path = Path(log_dir) / "metrics.csv"
    if not metrics_path.exists():
        return pd.DataFrame(columns=["epoch", "train_loss_epoch", "val_loss"])
    history = pd.read_csv(metrics_path)
    keep = [column for column in ["epoch", "step", "train_loss_epoch", "val_loss"] if column in history.columns]
    history = history[keep].copy()
    if "epoch" in history.columns:
        history["epoch"] = history["epoch"].ffill()
    history = history.groupby("epoch", dropna=True).last().reset_index()
    return history


def _resolve_csv_log_dir(results_dir: Path, preferred_log_dir: str | Path) -> Path:
    preferred = Path(preferred_log_dir)
    metrics_path = preferred / "metrics.csv"
    if metrics_path.exists():
        return preferred
    candidates = sorted((results_dir / "csv_logs" / "tft").glob("version_*"))
    for candidate in reversed(candidates):
        if (candidate / "metrics.csv").exists():
            return candidate
    return preferred


def _time_idx_for_date(frame: pd.DataFrame, value: pd.Timestamp) -> int:
    anchor = pd.Timestamp(frame["target_end_date"].min())
    return int((pd.Timestamp(value) - anchor).days // 7)


def _compute_wis(evaluation: pd.DataFrame, quantile_levels: tuple[float, ...]) -> pd.Series:
    lower_bounds = {}
    upper_bounds = {}
    for alpha in ALPHAS:
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        lower_name = f"quantile_{_format_quantile_name(lower_q)}"
        upper_name = f"quantile_{_format_quantile_name(upper_q)}"
        if lower_name not in evaluation.columns or upper_name not in evaluation.columns:
            return pd.Series(np.nan, index=evaluation.index)
        lower_bounds[alpha] = evaluation[lower_name].to_numpy()
        upper_bounds[alpha] = evaluation[upper_name].to_numpy()
    wis = weighted_interval_score(
        observed=evaluation["observation"].to_numpy(),
        median=evaluation["median"].to_numpy(),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    return pd.Series(wis, index=evaluation.index)


def _compute_interpolated_wis(evaluation: pd.DataFrame, quantile_levels: tuple[float, ...]) -> pd.Series:
    source_probs = np.asarray(quantile_levels, dtype=float)
    target_probs = np.asarray(FLUSIGHT_QUANTILES, dtype=float)
    source_cols = [f"quantile_{_format_quantile_name(q)}" for q in quantile_levels]
    source_matrix = evaluation[source_cols].to_numpy(dtype=float)

    interpolated_matrix = np.vstack(
        [
            linear_quantile_interpolation(source_probs, row, target_probs)
            for row in source_matrix
        ]
    )

    lower_bounds = {}
    upper_bounds = {}
    for alpha in ALPHAS:
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        lower_idx = FLUSIGHT_QUANTILES.index(lower_q)
        upper_idx = FLUSIGHT_QUANTILES.index(upper_q)
        lower_bounds[alpha] = interpolated_matrix[:, lower_idx]
        upper_bounds[alpha] = interpolated_matrix[:, upper_idx]

    median_idx = FLUSIGHT_QUANTILES.index(0.5)
    interpolated_wis = weighted_interval_score(
        observed=evaluation["observation"].to_numpy(),
        median=interpolated_matrix[:, median_idx],
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    return pd.Series(interpolated_wis, index=evaluation.index)


def _build_summary_table(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, frame in evaluation.groupby("split"):
        rows.append(
            {
                "split": split,
                "n_rows": int(len(frame)),
                "wis_mean": float(frame["wis"].mean()) if frame["wis"].notna().any() else float("nan"),
                "interpolated_wis_mean": float(frame["interpolated_wis"].mean()),
                "mse": mean_squared_error(frame["observation"], frame["median"]),
                "pearson_corr": pearson_correlation(frame["observation"], frame["median"]),
            }
        )
    rows.append(
        {
            "split": "overall",
            "n_rows": int(len(evaluation)),
            "wis_mean": float(evaluation["wis"].mean()) if evaluation["wis"].notna().any() else float("nan"),
            "interpolated_wis_mean": float(evaluation["interpolated_wis"].mean()),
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
                "wis_mean": float(frame["wis"].mean()) if frame["wis"].notna().any() else float("nan"),
                "interpolated_wis_mean": float(frame["interpolated_wis"].mean()),
                "mse": mean_squared_error(frame["observation"], frame["median"]),
                "pearson_corr": pearson_correlation(frame["observation"], frame["median"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "horizon"]).reset_index(drop=True)


def _plot_training_history(history: pd.DataFrame, results_dir: Path) -> None:
    if history.empty or "epoch" not in history.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if "train_loss_epoch" in history.columns and history["train_loss_epoch"].notna().any():
        ax.plot(history["epoch"], history["train_loss_epoch"], marker="o", linewidth=2, label="Train loss")
    if "val_loss" in history.columns and history["val_loss"].notna().any():
        ax.plot(history["epoch"], history["val_loss"], marker="o", linewidth=2, label="Valid loss")
    ax.set_title("TFT Loss Curves", loc="left", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Quantile loss")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(results_dir / "training_history.png", dpi=180)
    plt.close(fig)


def _plot_forecast_overview(evaluation: pd.DataFrame, results_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    us = evaluation[(evaluation["location"] == "US") & (evaluation["split"] == "test")].copy()
    for ax, horizon in zip(axes, [0, 3]):
        frame = us[us["horizon"] == horizon].sort_values("target_end_date")
        ax.plot(frame["target_end_date"], frame["observation"], color="#111111", linewidth=2.0, label="Observed")
        ax.plot(frame["target_end_date"], frame["median"], color="#0b6e4f", linewidth=1.8, label="TFT median")
        ax.fill_between(
            frame["target_end_date"],
            frame["quantile_0_1"],
            frame["quantile_0_9"],
            color="#4daf7c",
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
        metric_column = "wis_mean" if horizon_summary["wis_mean"].notna().any() else "interpolated_wis_mean"
        axes[0].plot(frame["horizon"], frame[metric_column], marker="o", linewidth=2, color=colors[split], label=split)
        axes[1].plot(frame["horizon"], frame["mse"], marker="o", linewidth=2, color=colors[split], label=split)
    title = "WIS by Horizon" if horizon_summary["wis_mean"].notna().any() else "Interpolated WIS by Horizon"
    ylabel = "WIS" if horizon_summary["wis_mean"].notna().any() else "Interpolated WIS"
    axes[0].set_title(title, loc="left", fontweight="bold")
    axes[1].set_title("MSE by Horizon", loc="left", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Horizon")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.legend(loc="upper left")
    axes[0].set_ylabel(ylabel)
    axes[1].set_ylabel("MSE")
    fig.tight_layout()
    fig.savefig(results_dir / "metric_trends.png", dpi=180)
    plt.close(fig)


def _write_summary_markdown(
    summary: pd.DataFrame,
    horizon_summary: pd.DataFrame,
    training_meta: dict[str, object],
    results_dir: Path,
) -> None:
    lines = [
        "# TFT Baseline Summary",
        "",
        f"- Run name: `{training_meta['wandb_run_name']}`",
        f"- Best checkpoint: `{training_meta['best_checkpoint']}`",
        f"- Best validation loss: `{training_meta['best_valid_nll']:.4f}`",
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


if __name__ == "__main__":
    main()
