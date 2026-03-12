"""Train and evaluate a minimal DeepAR baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from contextlib import nullcontext
import os
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb

from data import (
    DeepARWindowDataset,
    build_inference_examples,
    build_location_index,
    build_split_windows,
    build_training_windows,
    load_flusight_hospital_admissions,
)
from metrics import mean_squared_error, pearson_correlation, weighted_interval_score
from models import DeepARConfig, DeepARModel
from splits import DEFAULT_SEASONAL_SPLIT, build_scoring_table, get_reference_dates


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = ROOT / "results" / "deepar_baseline"
HORIZONS = [0, 1, 2, 3]
QUANTILES = [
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
ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


@dataclass(frozen=True)
class TrainingConfig:
    context_length: int = 24
    prediction_length: int = 4
    embedding_dim: int = 12
    hidden_size: int = 40
    num_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 20
    patience: int = 5
    num_samples: int = 400
    random_seed: int = 7
    require_gpu: bool = True
    wandb_project: str = "dpredict"
    wandb_run_name: str = ""
    wandb_mode: str = "online"
    validation_metric_window: int = 256


def _default_run_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"deepar-hosp-h4-c24-h40-l2-{timestamp}"


def _get_results_dir() -> Path:
    results_dir = os.environ.get("DEEPAR_RESULTS_DIR")
    return Path(results_dir) if results_dir else DEFAULT_RESULTS_DIR


def _config_from_env() -> TrainingConfig:
    base = TrainingConfig()
    env = os.environ
    values = {
        "context_length": int(env.get("DEEPAR_CONTEXT_LENGTH", base.context_length)),
        "prediction_length": int(env.get("DEEPAR_PREDICTION_LENGTH", base.prediction_length)),
        "embedding_dim": int(env.get("DEEPAR_EMBEDDING_DIM", base.embedding_dim)),
        "hidden_size": int(env.get("DEEPAR_HIDDEN_SIZE", base.hidden_size)),
        "num_layers": int(env.get("DEEPAR_NUM_LAYERS", base.num_layers)),
        "dropout": float(env.get("DEEPAR_DROPOUT", base.dropout)),
        "learning_rate": float(env.get("DEEPAR_LEARNING_RATE", base.learning_rate)),
        "batch_size": int(env.get("DEEPAR_BATCH_SIZE", base.batch_size)),
        "max_epochs": int(env.get("DEEPAR_MAX_EPOCHS", base.max_epochs)),
        "patience": int(env.get("DEEPAR_PATIENCE", base.patience)),
        "num_samples": int(env.get("DEEPAR_NUM_SAMPLES", base.num_samples)),
        "random_seed": int(env.get("DEEPAR_RANDOM_SEED", base.random_seed)),
        "require_gpu": env.get("DEEPAR_REQUIRE_GPU", "1") != "0",
        "wandb_project": env.get("WANDB_PROJECT", base.wandb_project),
        "wandb_run_name": env.get("WANDB_RUN_NAME", ""),
        "wandb_mode": env.get("WANDB_MODE", base.wandb_mode),
        "validation_metric_window": int(env.get("DEEPAR_VALID_WINDOW", base.validation_metric_window)),
    }
    cfg = replace(base, **values)
    if not cfg.wandb_run_name:
        cfg = replace(cfg, wandb_run_name=_default_run_name())
    return cfg


def main() -> None:
    results_dir = _get_results_dir()
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    train_cfg = _config_from_env()
    torch.manual_seed(train_cfg.random_seed)
    torch.set_float32_matmul_precision("high")

    truth = load_flusight_hospital_admissions(ROOT)
    location_to_idx = build_location_index(truth)
    reference_dates = get_reference_dates(truth, DEFAULT_SEASONAL_SPLIT, horizons=HORIZONS)
    scoring_table = build_scoring_table(truth, reference_dates, horizons=HORIZONS)

    train_examples = build_training_windows(
        truth=truth,
        split=DEFAULT_SEASONAL_SPLIT,
        context_length=train_cfg.context_length,
        prediction_length=train_cfg.prediction_length,
    )
    valid_examples = build_split_windows(
        truth=truth,
        split=DEFAULT_SEASONAL_SPLIT,
        split_name="valid",
        context_length=train_cfg.context_length,
        prediction_length=train_cfg.prediction_length,
    )
    train_dataset = DeepARWindowDataset(train_examples, location_to_idx)
    valid_dataset = DeepARWindowDataset(valid_examples, location_to_idx)

    if train_cfg.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DeepAR training, but no GPU is available to PyTorch.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepARModel(
        DeepARConfig(
            num_locations=len(location_to_idx),
            context_length=train_cfg.context_length,
            prediction_length=train_cfg.prediction_length,
            embedding_dim=train_cfg.embedding_dim,
            hidden_size=train_cfg.hidden_size,
            num_layers=train_cfg.num_layers,
            dropout=train_cfg.dropout,
        )
    ).to(device)

    training_meta = dict(asdict(train_cfg))
    training_meta["device"] = str(device)
    training_meta["num_train_windows"] = len(train_dataset)
    training_meta["num_valid_windows"] = len(valid_dataset)
    training_meta["num_locations"] = len(location_to_idx)

    wandb_run = wandb.init(
        project=train_cfg.wandb_project,
        name=train_cfg.wandb_run_name,
        dir=str(results_dir),
        mode=os.environ.get("WANDB_MODE", train_cfg.wandb_mode),
        config=training_meta,
    )

    training_history, checkpoint_meta = train_model(
        model,
        train_dataset,
        valid_dataset,
        train_cfg,
        device,
        wandb_run,
        results_dir,
    )
    forecasts = predict_scoring_table(model, truth, scoring_table, location_to_idx, train_cfg, device)
    evaluation = scoring_table.merge(
        forecasts,
        how="inner",
        on=["reference_date", "target_end_date", "location", "location_name", "horizon", "split"],
    )
    evaluation["wis"] = _compute_wis(evaluation)
    evaluation["squared_error"] = (evaluation["observation"] - evaluation["median"]) ** 2

    summary = _build_summary_table(evaluation)
    horizon_summary = _build_horizon_summary_table(evaluation)

    training_meta.update(checkpoint_meta)
    history_frame = pd.DataFrame(training_history)
    history_frame.to_csv(results_dir / "training_history.csv", index=False)
    pd.DataFrame([training_meta]).to_csv(results_dir / "training_config.csv", index=False)
    _plot_training_history(history_frame, results_dir)
    forecasts.to_csv(results_dir / "forecasts.csv", index=False)
    evaluation.to_csv(results_dir / "evaluation_rows.csv", index=False)
    summary.to_csv(results_dir / "summary_metrics.csv", index=False)
    horizon_summary.to_csv(results_dir / "summary_by_horizon.csv", index=False)
    _plot_forecast_overview(evaluation, results_dir)
    _plot_metric_trends(horizon_summary, results_dir)
    _write_summary_markdown(summary, horizon_summary, training_meta, results_dir)
    if wandb_run is not None:
        wandb_run.log(
            {
                "final/overall_wis": float(summary.loc[summary["split"] == "overall", "wis_mean"].iloc[0]),
                "final/overall_mse": float(summary.loc[summary["split"] == "overall", "mse"].iloc[0]),
                "final/valid_wis": float(summary.loc[summary["split"] == "valid", "wis_mean"].iloc[0]),
                "final/test_wis": float(summary.loc[summary["split"] == "test", "wis_mean"].iloc[0]),
            }
        )
        wandb_run.finish()


def train_model(
    model: DeepARModel,
    train_dataset: DeepARWindowDataset,
    valid_dataset: DeepARWindowDataset,
    train_cfg: TrainingConfig,
    device: torch.device,
    wandb_run: object | None,
    results_dir: Path,
) -> tuple[list[dict[str, float]], dict[str, float | int | str]]:
    loader = DataLoader(train_dataset, batch_size=train_cfg.batch_size, shuffle=True, drop_last=False)
    valid_loader = DataLoader(valid_dataset, batch_size=train_cfg.batch_size, shuffle=False, drop_last=False)
    valid_metric_loader = DataLoader(
        valid_dataset,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_loss = float("inf")
    best_state = None
    best_epoch = -1
    wait = 0
    history = []

    epoch_bar = tqdm(range(1, train_cfg.max_epochs + 1), desc="DeepAR epochs", leave=True)
    for epoch in epoch_bar:
        model.train()
        batch_losses = []
        train_bar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
        for batch in train_bar:
            optimizer.zero_grad()
            batch = {key: value.to(device) for key, value in batch.items()}
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_context:
                outputs = model(
                    location_idx=batch["location_idx"],
                    context_values=batch["context_values"],
                    context_time_features=batch["context_time_features"],
                    future_time_features=batch["future_time_features"],
                    future_values=batch["future_values"],
                )
                loss = model.negative_log_likelihood(outputs, batch["future_values"])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            batch_losses.append(float(loss.item()))
            train_bar.set_postfix(train_nll=f"{batch_losses[-1]:.4f}")
        epoch_loss = float(sum(batch_losses) / max(len(batch_losses), 1))
        valid_loss = evaluate_validation_nll(model, valid_loader, device)
        valid_metrics = evaluate_validation_forecasts(
            model=model,
            valid_loader=valid_metric_loader,
            device=device,
            num_samples=train_cfg.num_samples,
            max_windows=train_cfg.validation_metric_window,
        )
        record = {
            "epoch": epoch,
            "train_nll": epoch_loss,
            "valid_nll": valid_loss,
            "valid_wis": valid_metrics["wis"],
            "valid_mse": valid_metrics["mse"],
        }
        history.append(record)
        epoch_bar.set_postfix(
            train_nll=f"{epoch_loss:.4f}",
            valid_nll=f"{valid_loss:.4f}",
            valid_wis=f"{valid_metrics['wis']:.2f}",
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train/nll": epoch_loss,
                    "valid/nll": valid_loss,
                    "valid_sample/wis": valid_metrics["wis"],
                    "valid_sample/mse": valid_metrics["mse"],
                    "train/lr": optimizer.param_groups[0]["lr"],
                }
            )
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "valid_nll": valid_loss,
                    "state_dict": best_state,
                    "config": asdict(train_cfg),
                },
                results_dir / "checkpoints" / "best_nll.pt",
            )
            wait = 0
        else:
            wait += 1
            if wait >= train_cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    history = [
        {**row, "is_best_nll": int(row["epoch"] == best_epoch)}
        for row in history
    ]
    return history, {
        "best_epoch_by_valid_nll": best_epoch,
        "best_valid_nll": float(best_loss),
        "best_checkpoint": str(results_dir / "checkpoints" / "best_nll.pt"),
    }


def evaluate_validation_nll(
    model: DeepARModel,
    valid_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute mean validation negative log-likelihood."""

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in valid_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_context:
                outputs = model(
                    location_idx=batch["location_idx"],
                    context_values=batch["context_values"],
                    context_time_features=batch["context_time_features"],
                    future_time_features=batch["future_time_features"],
                    future_values=batch["future_values"],
                )
                loss = model.negative_log_likelihood(outputs, batch["future_values"])
            losses.append(float(loss.item()))
    model.train()
    if not losses:
        return float("nan")
    return float(sum(losses) / max(len(losses), 1))


def evaluate_validation_forecasts(
    model: DeepARModel,
    valid_loader: DataLoader,
    device: torch.device,
    num_samples: int,
    max_windows: int,
) -> dict[str, float]:
    """Evaluate sampled forecast metrics on a small validation subset."""

    model.eval()
    collected_wis: list[float] = []
    collected_mse: list[float] = []
    processed = 0
    quantile_tensor = torch.tensor(QUANTILES, dtype=torch.float32)
    median_idx = QUANTILES.index(0.5)
    bar_total = max_windows if max_windows > 0 else None
    with torch.no_grad():
        metric_bar = tqdm(valid_loader, desc="valid sample inference", leave=False, total=None)
        for batch in metric_bar:
            if max_windows and processed >= max_windows:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_context:
                outputs = model(
                    location_idx=batch["location_idx"],
                    context_values=batch["context_values"],
                    context_time_features=batch["context_time_features"],
                    future_time_features=batch["future_time_features"],
                    num_samples=num_samples,
                )
            samples = outputs["samples"].cpu()
            future_values = batch["future_values"].cpu()
            batch_size = samples.shape[0]
            take = batch_size if not max_windows else min(batch_size, max_windows - processed)
            samples = samples[:take]
            future_values = future_values[:take]
            quantiles = torch.quantile(samples, quantile_tensor, dim=1)
            median = quantiles[median_idx]
            observed = future_values
            batch_wis = _compute_wis_tensor(observed, median, quantiles)
            collected_wis.extend(batch_wis.mean(dim=1).tolist())
            collected_mse.extend(((observed - median) ** 2).mean(dim=1).tolist())
            processed += take
            metric_bar.set_postfix(valid_wis=f"{float(torch.tensor(collected_wis).mean()):.2f}")
            if max_windows and processed >= max_windows:
                break
    model.train()
    if not collected_wis:
        return {"wis": float("nan"), "mse": float("nan")}
    return {
        "wis": float(sum(collected_wis) / len(collected_wis)),
        "mse": float(sum(collected_mse) / len(collected_mse)),
    }


def _compute_wis_tensor(
    observed: torch.Tensor,
    median: torch.Tensor,
    quantiles: torch.Tensor,
) -> torch.Tensor:
    """Compute WIS for batched validation windows."""

    observed = observed.float()
    median = median.float()
    quantiles = quantiles.float()
    wis = 0.5 * torch.abs(observed - median)
    for alpha in ALPHAS:
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2
        lower_idx = QUANTILES.index(lower_q)
        upper_idx = QUANTILES.index(upper_q)
        lower = quantiles[lower_idx]
        upper = quantiles[upper_idx]
        width = upper - lower
        below = torch.clamp(lower - observed, min=0.0)
        above = torch.clamp(observed - upper, min=0.0)
        wis = wis + 0.5 * alpha * (width + (2.0 / alpha) * below + (2.0 / alpha) * above)
    return wis / (len(ALPHAS) + 0.5)


def _plot_training_history(history: pd.DataFrame, results_dir: Path) -> None:
    """Write a local loss-curve plot to the results directory."""

    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_nll"], marker="o", linewidth=2, label="Train NLL")
    if "valid_nll" in history.columns and history["valid_nll"].notna().any():
        ax.plot(history["epoch"], history["valid_nll"], marker="o", linewidth=2, label="Valid NLL")
    ax.set_title("DeepAR Loss Curves", loc="left", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative log-likelihood")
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
        ax.plot(frame["target_end_date"], frame["median"], color="#0b6e4f", linewidth=1.8, label="DeepAR median")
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
    training_meta: dict[str, object],
    results_dir: Path,
) -> None:
    lines = [
        "# DeepAR Baseline Summary",
        "",
        f"- Run name: `{training_meta['wandb_run_name']}`",
        f"- Best checkpoint: `{training_meta['best_checkpoint']}`",
        f"- Best epoch by validation NLL: `{training_meta['best_epoch_by_valid_nll']}`",
        f"- Best validation NLL: `{training_meta['best_valid_nll']:.4f}`",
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


def predict_scoring_table(
    model: DeepARModel,
    truth: pd.DataFrame,
    scoring_table: pd.DataFrame,
    location_to_idx: dict[str, int],
    train_cfg: TrainingConfig,
    device: torch.device,
) -> pd.DataFrame:
    inference_examples = build_inference_examples(
        truth=truth,
        scoring_table=scoring_table,
        context_length=train_cfg.context_length,
        prediction_length=train_cfg.prediction_length,
    )
    inference_dataset = DeepARWindowDataset(inference_examples, location_to_idx)
    inference_loader = DataLoader(inference_dataset, batch_size=train_cfg.batch_size, shuffle=False, drop_last=False)
    metadata = [
        {
            "reference_date": example.reference_date,
            "location": example.location,
            "location_name": example.location_name,
        }
        for example in inference_examples
    ]
    forecasts = []
    model.eval()
    with torch.no_grad():
        offset = 0
        infer_bar = tqdm(inference_loader, desc="deepar inference", leave=True)
        for batch in infer_bar:
            batch_size = int(batch["location_idx"].shape[0])
            batch_meta = metadata[offset : offset + batch_size]
            offset += batch_size
            location_idx = batch["location_idx"].to(device)
            context_values = batch["context_values"].to(device)
            context_time_features = batch["context_time_features"].to(device)
            future_time_features = batch["future_time_features"].to(device)
            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else nullcontext()
            )
            with autocast_context:
                outputs = model(
                    location_idx=location_idx,
                    context_values=context_values,
                    context_time_features=context_time_features,
                    future_time_features=future_time_features,
                    num_samples=train_cfg.num_samples,
                )
            samples = outputs["samples"].cpu()
            quantile_tensor = torch.tensor(QUANTILES, dtype=samples.dtype)
            quantiles = torch.quantile(samples, quantile_tensor, dim=1)
            for row_idx, meta in enumerate(batch_meta):
                for horizon in HORIZONS:
                    row = {
                        "reference_date": meta["reference_date"],
                        "target_end_date": meta["reference_date"] + pd.Timedelta(days=7 * horizon),
                        "location": meta["location"],
                        "location_name": meta["location_name"],
                        "horizon": horizon,
                        "split": DEFAULT_SEASONAL_SPLIT.split_name_for_date(meta["reference_date"]),
                        "median": float(quantiles[QUANTILES.index(0.5), row_idx, horizon].item()),
                    }
                    for quantile_idx, quantile in enumerate(QUANTILES):
                        row[f"quantile_{_format_quantile_name(quantile)}"] = float(
                            quantiles[quantile_idx, row_idx, horizon].item()
                        )
                    forecasts.append(row)
    return pd.DataFrame(forecasts)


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


def _format_quantile_name(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text.replace(".", "_")


if __name__ == "__main__":
    main()
