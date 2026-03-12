# TFT Ablations

## Goal

These ablations were run to understand the shape-bias tradeoff in the TFT baseline on FluSight hospitalization forecasting.

The main questions were:
- whether the target transformation affects calibration and shape tracking
- whether asking TFT to predict many quantiles contributes to systematic bias

All runs used the same core TFT setup unless otherwise noted:
- PyTorch Forecasting TFT
- `max_encoder_length=52`
- `prediction_length=4`
- `hidden_size=64`
- `lstm_layers=2`
- `attention_head_size=4`
- `hidden_continuous_size=32`
- `dropout=0.1`
- `learning_rate=1e-3`

## Baseline TFT

Directory:
- `results/tft_baseline/`

Configuration:
- target transformation: `softplus`
- quantiles: full FluSight grid of 23 quantiles

Key results:
- valid `WIS = 135.6`
- test `WIS = 441.6`
- valid `MSE = 1.05e6`
- test `MSE = 5.76e6`
- test Pearson correlation = `0.949`
- test aggregate bias = `+109.2%`

Interpretation:
- shape tracking was very strong
- calibration was poor
- the model strongly overpredicted on test, especially at longer horizons

## No-Softplus Encoder Normalizer

Directory:
- `results/tft_ablations/no_softplus_encoder_norm/`

Configuration:
- target transformation: none
- quantiles: full FluSight grid of 23 quantiles

Key results:
- valid `WIS = 142.1`
- test `WIS = 296.5`
- valid `MSE = 9.64e5`
- test `MSE = 4.74e6`
- test Pearson correlation = `0.837`
- test aggregate bias = `+51.6%`

Interpretation:
- removing `softplus` materially reduced positive bias
- held-out `WIS` and `MSE` improved relative to the original TFT
- shape correlation weakened
- this suggests `softplus` was helping the model preserve temporal structure, but at the cost of worse scale calibration in the full-quantile setup

## Log1p Target

Directory:
- `results/tft_ablations/log1p_target/`

Configuration:
- target column: `log1p(observation)`
- target transformation: none
- quantiles: full FluSight grid of 23 quantiles

Key results:
- valid `WIS = 134.9`
- test `WIS = 479.4`
- valid `MSE = 1.27e6`
- test `MSE = 1.08e7`
- test Pearson correlation = `0.920`
- test aggregate bias = `+139.7%`

Interpretation:
- `log1p` did not solve the calibration problem
- shape remained strong, but back-transformed forecasts overpredicted badly on test
- this was worse than both the original TFT and the no-softplus ablation on test accuracy

## Quantile-Set Ablation

### P10 / P50 / P90

Directory:
- `results/tft_ablations/q10_q50_q90/`

Configuration:
- target transformation: `softplus`
- quantiles: `0.1, 0.5, 0.9`

Key results:
- `WIS` not computed because the full FluSight quantile grid was not available
- valid `MSE = 1.12e6`
- test `MSE = 2.39e6`
- valid Pearson correlation = `0.938`
- test Pearson correlation = `0.849`
- valid aggregate bias = `-21.2%`
- test aggregate bias = `+41.4%`

Interpretation:
- reducing TFT to three quantiles improved the shape-bias balance substantially
- test bias dropped sharply relative to the full-quantile TFT
- test MSE improved substantially
- Pearson correlation stayed strong, though lower than the original full-quantile TFT

### P10 / P30 / P50 / P70 / P90

Directory:
- `results/tft_ablations/q10_q30_q50_q70_q90/`

Configuration:
- target transformation: `softplus`
- quantiles: `0.1, 0.3, 0.5, 0.7, 0.9`

Key results:
- `WIS` not computed because the full FluSight quantile grid was not available
- valid `MSE = 1.12e6`
- test `MSE = 3.44e6`
- valid Pearson correlation = `0.930`
- test Pearson correlation = `0.929`
- valid aggregate bias = `-18.0%`
- test aggregate bias = `+74.3%`

Interpretation:
- adding `P30` and `P70` improved shape correlation strongly
- but it also pushed bias back up and worsened test MSE
- this suggests the quantile burden is part of the calibration problem: as TFT is asked to fit a richer portion of the predictive distribution, it moves back toward conservative, upward-shifted forecasts

## Main Findings

1. The original TFT was good at tracking epidemic-wave shape but badly overpredicted magnitude on test.

2. Removing `softplus` improved calibration and point accuracy, but weakened shape tracking.

3. Modeling the target in `log1p` space did not help; it preserved shape but made test overprediction worse after inversion.

4. The number of predicted quantiles matters.
   - `3` quantiles gave the best balance of bias and MSE.
   - `5` quantiles improved shape further, but moved the model back toward overprediction.
   - the full 23-quantile FluSight grid produced the strongest shape correlation but the worst calibration.

5. For this dataset, TFT appears sensitive to the interaction between:
   - target transformation
   - quantile burden
   - scale calibration

## Current Interpretation

The evidence so far suggests that the TFT architecture is capable of learning the epidemic-wave shape, but its calibration deteriorates when it is asked to fit a richer quantile set under the current setup.

The cleanest current picture is:
- more quantiles -> stronger shape tracking, worse bias
- fewer quantiles -> weaker shape tracking, better calibration

This makes the quantile-set choice itself an important modeling decision, not just an output-format detail.
