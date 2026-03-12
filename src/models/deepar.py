"""Minimal PyTorch DeepAR baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class DeepARConfig:
    """Configuration for the simplified DeepAR model."""

    num_locations: int
    context_length: int = 24
    prediction_length: int = 4
    embedding_dim: int = 12
    hidden_size: int = 40
    num_layers: int = 2
    dropout: float = 0.1
    time_feature_dim: int = 2
    min_scale: float = 1.0


class DeepARModel(nn.Module):
    """Global autoregressive LSTM with negative-binomial output."""

    def __init__(self, config: DeepARConfig) -> None:
        super().__init__()
        self.config = config
        self.location_embedding = nn.Embedding(config.num_locations, config.embedding_dim)
        self.rnn = nn.LSTM(
            input_size=1 + config.time_feature_dim + config.embedding_dim,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.param_proj = nn.Linear(config.hidden_size, 2)
        self.softplus = nn.Softplus()

    def forward(
        self,
        location_idx: torch.Tensor,
        context_values: torch.Tensor,
        context_time_features: torch.Tensor,
        future_time_features: torch.Tensor,
        future_values: torch.Tensor | None = None,
        num_samples: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run teacher-forced training or autoregressive sampling."""

        scale = self._compute_scale(context_values)
        hidden = self._encode_context(location_idx, context_values, context_time_features, scale)
        if future_values is not None:
            return self._teacher_forced_decode(
                hidden=hidden,
                location_idx=location_idx,
                context_values=context_values,
                future_values=future_values,
                future_time_features=future_time_features,
                scale=scale,
            )
        if num_samples is None:
            raise ValueError("num_samples must be provided for inference.")
        return self._sample_decode(
            hidden=hidden,
            location_idx=location_idx,
            context_values=context_values,
            future_time_features=future_time_features,
            scale=scale,
            num_samples=num_samples,
        )

    def negative_log_likelihood(self, outputs: dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        """Compute mean negative log-likelihood for a batch."""

        distribution = self._negative_binomial(
            mean=outputs["mean"],
            alpha=outputs["alpha"],
        )
        return -distribution.log_prob(target).mean()

    def _encode_context(
        self,
        location_idx: torch.Tensor,
        context_values: torch.Tensor,
        context_time_features: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self._build_inputs(location_idx, context_values / scale, context_time_features)
        _, hidden = self.rnn(inputs)
        return hidden

    def _teacher_forced_decode(
        self,
        hidden: tuple[torch.Tensor, torch.Tensor],
        location_idx: torch.Tensor,
        context_values: torch.Tensor,
        future_values: torch.Tensor,
        future_time_features: torch.Tensor,
        scale: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prev_value = context_values[:, -1:] / scale
        means = []
        alphas = []
        for step in range(self.config.prediction_length):
            time_feat = future_time_features[:, step : step + 1, :]
            decoder_input = self._build_inputs(location_idx, prev_value, time_feat)
            output, hidden = self.rnn(decoder_input, hidden)
            mean, alpha = self._project_distribution(output[:, -1, :], scale)
            means.append(mean)
            alphas.append(alpha)
            prev_value = future_values[:, step : step + 1] / scale
        return {
            "mean": torch.cat(means, dim=1),
            "alpha": torch.cat(alphas, dim=1),
        }

    def _sample_decode(
        self,
        hidden: tuple[torch.Tensor, torch.Tensor],
        location_idx: torch.Tensor,
        context_values: torch.Tensor,
        future_time_features: torch.Tensor,
        scale: torch.Tensor,
        num_samples: int,
    ) -> dict[str, torch.Tensor]:
        batch_size = location_idx.size(0)
        repeated_location = location_idx.repeat_interleave(num_samples)
        repeated_time = future_time_features.repeat_interleave(num_samples, dim=0)
        repeated_scale = scale.repeat_interleave(num_samples, dim=0)
        h, c = hidden
        hidden_state = (
            h.repeat_interleave(num_samples, dim=1).contiguous(),
            c.repeat_interleave(num_samples, dim=1).contiguous(),
        )
        prev_value = (context_values[:, -1:] / scale).repeat_interleave(num_samples, dim=0)
        trajectory = []
        mean_steps = []
        alpha_steps = []
        for step in range(self.config.prediction_length):
            time_feat = repeated_time[:, step : step + 1, :]
            decoder_input = self._build_inputs(repeated_location, prev_value, time_feat)
            output, hidden_state = self.rnn(decoder_input, hidden_state)
            mean, alpha = self._project_distribution(output[:, -1, :], repeated_scale)
            distribution = self._negative_binomial(mean=mean, alpha=alpha)
            sample = distribution.sample()
            trajectory.append(sample)
            mean_steps.append(mean)
            alpha_steps.append(alpha)
            prev_value = sample / repeated_scale
        samples = torch.cat(trajectory, dim=1).view(batch_size, num_samples, self.config.prediction_length)
        means = torch.cat(mean_steps, dim=1).view(batch_size, num_samples, self.config.prediction_length)
        alphas = torch.cat(alpha_steps, dim=1).view(batch_size, num_samples, self.config.prediction_length)
        return {"samples": samples, "mean": means, "alpha": alphas}

    def _build_inputs(
        self,
        location_idx: torch.Tensor,
        scaled_values: torch.Tensor,
        time_features: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = self.location_embedding(location_idx).unsqueeze(1).expand(-1, scaled_values.size(1), -1)
        return torch.cat([scaled_values.unsqueeze(-1), time_features, embeddings], dim=-1)

    def _compute_scale(self, context_values: torch.Tensor) -> torch.Tensor:
        scale = context_values.mean(dim=1, keepdim=True).clamp_min(self.config.min_scale)
        return scale

    def _project_distribution(
        self,
        hidden_state: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.param_proj(hidden_state)
        raw_mean = params[:, 0:1]
        raw_alpha = params[:, 1:2]
        mean = self.softplus(raw_mean) * scale + 1e-6
        alpha = self.softplus(raw_alpha) + 1e-6
        return mean, alpha

    @staticmethod
    def _negative_binomial(mean: torch.Tensor, alpha: torch.Tensor) -> torch.distributions.NegativeBinomial:
        total_count = 1.0 / alpha
        probs = mean / (mean + total_count)
        return torch.distributions.NegativeBinomial(total_count=total_count, probs=probs)
