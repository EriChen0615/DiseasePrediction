# Evaluation Notes

## Main Point

For FluSight, forecasts are typically submitted as quantiles rather than full predictive distributions. As a result, evaluation is based on quantile-compatible proper scoring rules.

The key practical takeaway is:

- WIS is a way to evaluate quantile-based probabilistic forecasts
- lower WIS is better
- relative WIS compares a model against the FluSight baseline

For this project, the default reported metrics should be:

- `WIS`
- `MSE`
- `CRPS` when a valid full-distribution or sample-based representation is available
- `logS` when a valid full-distribution or sample-based representation is available

## Proper Scoring Rules

A proper scoring rule rewards honest probabilistic forecasting. A forecaster achieves the best expected score by reporting their true predictive beliefs rather than artificially sharp or artificially vague uncertainty.

For this project, this matters because we want to evaluate not just point accuracy, but also the quality of uncertainty estimates.

## Quantile Loss

The basic building block is quantile loss, also called pinball loss.

For observed value `y` and predicted `tau`-quantile `q_tau`:

`rho_tau` measures whether the quantile is placed correctly relative to the realized outcome.

High quantiles are penalized more when they are too low, and low quantiles are penalized more when they are too high.

## CRPS

CRPS stands for Continuous Ranked Probability Score.

It evaluates a full predictive distribution against an observed scalar outcome. It can be written as an integral over quantile losses across all quantile levels. Intuitively, CRPS measures the quality of the entire predictive distribution.

Practical interpretation:

- full distribution available -> CRPS is a natural choice
- only quantiles available -> use WIS as a discrete approximation

## Interval Score

Interval Score (IS) evaluates one central prediction interval.

It rewards:

- narrow intervals
- that still contain the truth

If the observed value falls inside the interval, the score is the interval width. If the observed value falls outside, an additional penalty is added.

So IS balances:

- sharpness
- calibration

## Weighted Interval Score

WIS combines:

- median absolute error
- interval scores at multiple interval levels

This makes WIS suitable for forecast hubs that collect a finite set of quantiles.

The important intuition is:

- CRPS averages quantile loss over all quantiles
- WIS averages over only the submitted quantiles and intervals
- therefore WIS is a discrete approximation to CRPS

## Important Clarification

WIS does not require the full predictive density. It only requires the submitted quantiles or intervals.

That is exactly why it is used in FluSight and similar forecast hubs.
