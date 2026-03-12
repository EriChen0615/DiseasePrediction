# Temporal Fusion Transformer Baseline

## Summary

Temporal Fusion Transformer (TFT) is a strong multi-horizon forecasting baseline for settings with mixed covariate types:

- static covariates
- time-varying observed covariates
- time-varying known-future covariates

For this project, TFT is attractive because influenza forecasting is strongly seasonal and calendar effects can be represented as known future inputs.

## Core Modeling Idea

TFT is a hybrid architecture that combines:

- recurrent layers (LSTM) for local sequence processing
- self-attention for longer-range dependencies
- gating layers to suppress unnecessary components
- variable selection networks for feature importance

The original paper presents TFT as a multi-horizon forecasting architecture with built-in interpretability.

## Covariate Structure

The paper distinguishes three major input types:

- static covariates: do not change over time
- observed inputs: change over time and are only known when observed
- known inputs: change over time but are known in advance

For flu forecasting, this maps naturally to:

- static covariates: jurisdiction ID, population, region
- observed inputs: past hospital admissions, optional observed surveillance signals
- known inputs: epiweek, month, season-of-year, holiday indicators

## Output Type

TFT is trained as a direct quantile forecasting model.

This means:

- the model predicts multiple quantiles directly for each horizon
- training uses quantile loss (pinball loss)
- it does not inherently guarantee non-crossing quantiles

The original paper uses quantile regression for multi-horizon forecasting, but does not appear to add an explicit monotonicity constraint to prevent quantile crossing.

## Practical Consequence For Our Project

If we use TFT, we should explicitly handle quantile crossing.

Reasonable options are:

1. post-hoc sorting of predicted quantiles
2. monotone parameterization of quantile outputs
3. additional crossing penalty in the loss

The simplest first implementation is post-hoc sorting plus logging how often raw quantiles crossed.

## Interpretability

TFT exposes two main interpretability channels:

1. Variable importance through variable selection networks
2. Temporal importance through self-attention weights

Variable selection networks estimate which static, observed, and known-future variables are most useful. Attention weights indicate which time steps are influential for the forecast.

## Datasets Used In The Original Paper

The original TFT paper evaluates on four benchmark datasets:

- Electricity
- Traffic
- Retail
- Volatility

The paper also performs hyperparameter search on train/validation/test splits.

The Retail dataset is particularly relevant to our setting because it has strong calendar and seasonal structure, which supports using known future seasonal covariates in disease forecasting as well.

## Reliable Existing Implementations

Two strong open-source implementation options are:

### PyTorch Forecasting

- widely used TFT implementation in the PyTorch ecosystem
- includes a dedicated `TemporalFusionTransformer` model
- includes dataset abstractions for grouped time-series forecasting

Reference:

- https://pypi.org/project/pytorch-forecasting/

### Nixtla NeuralForecast

- actively maintained forecasting library
- includes TFT and other strong neural baselines
- supports static, historic, and future exogenous variables
- fits grouped multi-series forecasting workflows well

References:

- https://nixtlaverse.nixtla.io/neuralforecast/models.tft.html
- https://nixtlaverse.nixtla.io/neuralforecast/docs/getting-started/introduction.html

## Recommended Implementation Strategy

For this repository, the practical recommendation is:

1. treat TFT as a serious follow-up baseline after DeepAR
2. include strong seasonal known-future inputs such as epiweek features
3. use an existing implementation rather than writing TFT from scratch
4. explicitly handle quantile crossing in post-processing or model design

If choosing between current libraries:

- use PyTorch Forecasting for a classic TFT-focused implementation
- use NeuralForecast for a broader forecasting-library workflow and easier comparison with other neural baselines

## Sources

- TFT Google Research page: https://research.google/pubs/temporal-fusion-transformers-for-interpretable-multi-horizon-time-series-forecasting/
- TFT IJF record: https://ideas.repec.org/a/eee/intfor/v37y2021i4p1748-1764.html
- NeuralForecast TFT docs: https://nixtlaverse.nixtla.io/neuralforecast/models.tft.html
- PyTorch Forecasting package: https://pypi.org/project/pytorch-forecasting/
