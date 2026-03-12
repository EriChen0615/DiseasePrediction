# DeepAR Baseline

## Summary

For the first neural baseline in this project, the recommended starting point is a global DeepAR model trained across all jurisdictions.

This choice is aligned with the DeepAR paper's core framing: a single autoregressive recurrent model trained on many related time series to produce probabilistic forecasts.

## Paper-Aligned Design

The DeepAR paper motivates a model that:

- trains on a large collection of related time series
- predicts a probability distribution rather than only a point forecast
- uses autoregressive recurrent dynamics for multi-step forecasting

For this project, that maps naturally to:

- one shared model across all jurisdictions
- weekly influenza hospital admissions as the target
- probabilistic forecasts for FluSight horizons `0..3`

## Recommended First Configuration

The paper supports the architectural pattern, while practical hyperparameter defaults are usually taken from standard DeepAR reference implementations.

### Model

- RNN cell: `LSTM`
- RNN depth: `2`
- hidden size: `40`
- dropout: `0.1`
- likelihood: `negative_binomial`
- location embedding dimension: `8` to `16`

### Sequence Lengths

- prediction length: `4`
- context length: `24`

Rationale:

- prediction length `4` matches FluSight horizons `0..3`
- context length `24` gives recent history without making the input unnecessarily long

### Training

- optimizer: `Adam`
- learning rate: `1e-3`
- batch size: `64`
- max epochs: `50`
- early stopping patience: `5`
- gradient clipping: `1.0`
- weight decay: `1e-5`

### Inputs

Start with minimal covariates:

- past weekly hospital admissions
- location ID
- week-of-year or epiweek seasonal features

Add more only after the first baseline is working.

## Hyperparameters To Tune First

The first sweep should focus on:

1. `context_length`: `24`, `36`, `52`
2. `hidden_size`: `40`, `64`, `80`
3. `dropout`: `0.0`, `0.1`, `0.2`
4. `learning_rate`: `1e-3`, `3e-4`

These are the most likely to matter before tuning anything more exotic.

## Hyperparameter Search Findings

We ran a 41-run DeepAR sweep over:

- `context_length`: `24`, `52`
- `hidden_size`: `40`, `64`
- `num_layers`: `2`, `4`, `8`
- `learning_rate`: `1e-3`, `3e-4`
- `embedding_dim`: `12`, `24`

The final aggregate table is stored at:

- `results/deepar_hparam_search/grid_search_final_metrics.csv`

### Best Configuration By Validation NLL

Using the current model-selection rule of lowest validation NLL, the best run was:

- `context_length=24`
- `hidden_size=64`
- `num_layers=2`
- `learning_rate=1e-3`
- `embedding_dim=12`
- `dropout=0.1`

Key metrics for that run:

- `best_valid_nll=4.53`
- `valid_wis=115.8`
- `valid_mse=1.57e6`
- `test_wis=152.8`
- `test_mse=1.71e6`

### Main Findings

- Moderate-capacity DeepAR models worked best.
- Increasing `hidden_size` from `40` to `64` generally helped.
- `2` to `4` layers was the useful range.
- `8` layers was consistently poor and likely too deep for this dataset.
- `context_length=52` sometimes improved validation WIS, but did not consistently improve test performance.
- `embedding_dim=24` did not show a clear consistent advantage over `12`.
- `learning_rate` interacted with depth and context; `1e-3` worked best for the selected `2`-layer model, while `3e-4` helped some `4`-layer runs on test WIS.

### Horizon-Level Behavioral Finding

Across the selected DeepAR runs, horizon `0` forecasts were reasonably accurate, while horizon `3` forecasts were much less reliable and often made large visible mistakes. This matches the metric trend by horizon and suggests that longer-horizon epidemic phase tracking remains the main modeling weakness.

## Compact Ablation Table

Below is a compact rounded view of the completed search, sorted by `best_valid_nll`.

```text
run                                  ctx  hid  lyr  lr     emb  val_nll  valid_wis  valid_mse   test_wis  test_mse
deepar-grid-13-c24-h64-l2-d0p1        24   64    2  1e-3    12      4.5      115.8   1570750.1     152.8  1706016.1
deepar-grid-01-c24-h40-l2-d0p1        24   40    2  1e-3    12      4.5      116.9   1468916.2     159.9  1876171.6
deepar-grid-05-c24-h40-l4-d0p1        24   40    4  1e-3    12      4.5      122.1   1823307.8     158.5  1872495.0
deepar-grid-17-c24-h64-l4-d0p1        24   64    4  1e-3    12      4.6      117.2   1531807.9     185.6  2418378.8
deepar-grid-14-c24-h64-l2-d0p1        24   64    2  1e-3    24      4.6      113.9   1317794.1     154.4  1707447.6
deepar-grid-19-c24-h64-l4-d0p1        24   64    4  3e-4    12      4.6      118.9   1592429.4     148.6  1692438.3
deepar-grid-04-c24-h40-l2-d0p1        24   40    2  3e-4    24      4.6      124.3   1854646.2     175.5  2177044.0
deepar-grid-06-c24-h40-l4-d0p1        24   40    4  1e-3    24      4.6      140.0   2261683.1     168.1  2142907.2
deepar-grid-38-c52-h64-l2-d0p1        52   64    2  3e-4    24      4.6      102.7   1154934.7     206.8  3103465.0
deepar-grid-03-c24-h40-l2-d0p1        24   40    2  3e-4    12      4.6      122.9   1715500.0     163.4  1989859.3
deepar-grid-18-c24-h64-l4-d0p1        24   64    4  1e-3    24      4.6      133.5   2031072.8     161.1  1963344.6
deepar-grid-37-c52-h64-l2-d0p1        52   64    2  1e-3    12      4.6      101.1   1161333.1     193.5  2899117.5
deepar-grid-41-c52-h64-l4-d0p1        52   64    4  1e-3    12      4.6       87.4    854397.3     307.2  7256107.7
deepar-grid-02-c24-h40-l2-d0p1        24   40    2  1e-3    24      4.6      124.5   1738584.2     169.2  2131046.6
deepar-grid-15-c24-h64-l2-d0p1        24   64    2  3e-4    12      4.6      122.1   1712363.7     168.3  2013954.7
deepar-grid-25-c52-h40-l2-d0p1        52   40    2  1e-3    12      4.6      106.1   1177167.7     195.3  3219685.4
deepar-grid-26-c52-h40-l2-d0p1        52   40    2  1e-3    24      4.6      114.0   1508666.3     183.7  2733322.0
deepar-grid-27-c52-h40-l2-d0p1        52   40    2  3e-4    12      4.7      118.6   1481179.7     188.5  2470623.7
deepar-grid-07-c24-h40-l4-d0p1        24   40    4  3e-4    12      4.7      134.6   2127063.2     173.0  2201504.7
deepar-grid-39-c52-h64-l2-d0p1        52   64    2  3e-4    12      4.7      124.7   1867050.8     163.0  1696182.3
deepar-grid-30-c52-h40-l4-d0p1        52   40    4  1e-3    24      4.7      110.0   1418764.2     179.1  2602489.9
deepar-grid-28-c52-h40-l2-d0p1        52   40    2  3e-4    24      4.7      133.5   2082943.0     173.2  1782707.0
deepar-grid-08-c24-h40-l4-d0p1        24   40    4  3e-4    24      4.7      131.3   2164629.9     185.1  2450367.7
deepar-grid-40-c52-h64-l2-d0p1        52   64    2  3e-4    24      4.8      144.0   2552059.8     148.9  1219712.8
deepar-grid-16-c24-h64-l2-d0p1        24   64    2  3e-4    24      4.8      141.1   2012971.7     180.8  2249028.2
deepar-grid-29-c52-h40-l4-d0p1        52   40    4  1e-3    12      4.8      118.1   1656122.6     180.3  2224818.3
deepar-grid-31-c52-h40-l4-d0p1        52   40    4  3e-4    12      4.8      142.7   2680023.3     169.8  1359197.0
deepar-grid-32-c52-h40-l4-d0p1        52   40    4  3e-4    24      4.8      138.2   2539766.2     170.3  1264726.2
deepar-grid-20-c24-h64-l4-d0p1        24   64    4  3e-4    24      5.0      138.1   2062734.1     179.1  2292963.5
deepar-grid-23-c24-h64-l8-d0p1        24   64    8  3e-4    12      5.0      145.2   2023548.0     217.0  2677830.6
deepar-grid-12-c24-h40-l8-d0p1        24   40    8  3e-4    24      5.1      163.8   3571405.2     205.8  2602978.2
deepar-grid-34-c52-h40-l8-d0p1        52   40    8  1e-3    24      5.8      302.0   6620273.2     242.9  4266337.8
deepar-grid-33-c52-h40-l8-d0p1        52   40    8  1e-3    12      5.8      304.5   6640189.6     244.5  4358692.3
deepar-grid-35-c52-h40-l8-d0p1        52   40    8  3e-4    12      5.8      304.8   6661403.9     243.9  4366868.0
deepar-grid-36-c52-h40-l8-d0p1        52   40    8  3e-4    24      5.8      305.2   6692912.8     246.1  4442835.8
deepar-grid-09-c24-h40-l8-d0p1        24   40    8  1e-3    12      5.9      381.4   6377459.4     278.0  4685258.8
deepar-grid-22-c24-h64-l8-d0p1        24   64    8  1e-3    24      5.9      374.4   6423015.0     278.2  4728028.6
deepar-grid-21-c24-h64-l8-d0p1        24   64    8  1e-3    12      5.9      375.4   6404425.7     278.0  4706250.2
deepar-grid-10-c24-h40-l8-d0p1        24   40    8  1e-3    24      5.9      377.5   6386139.0     276.5  4646217.2
deepar-grid-24-c24-h64-l8-d0p1        24   64    8  3e-4    24      5.9      380.3   6424967.3     276.7  4589577.4
deepar-grid-11-c24-h40-l8-d0p1        24   40    8  3e-4    12      5.9      377.3   6342057.8     278.7  4675556.5
```

## Why Negative Binomial

Weekly hospital admissions are nonnegative counts and can be overdispersed.

The standard DeepAR reference implementation supports `negative_binomial` for count data, which makes it the most natural first likelihood choice for this task.

## Reference Implementations

The main reference implementations to look at are:

### Amazon SageMaker DeepAR

Official documentation:

- https://docs.aws.amazon.com/en_us/sagemaker/latest/dg/deepar.html
- https://docs.aws.amazon.com/en_en/sagemaker/latest/dg/deepar_how-it-works.html
- https://docs.aws.amazon.com/sagemaker/latest/dg/deepar_hyperparameters.html

Why it matters:

- this is one of the canonical production implementations of DeepAR
- the docs clearly describe `context_length`, `prediction_length`, likelihood choice, training windows, and tuning

### GluonTS DeepAR

Official project:

- https://github.com/awslabs/gluonts

Relevant estimator documentation:

- https://ts.gluon.ai/stable/api/gluonts/gluonts.torch.model.deepar.estimator.html

Why it matters:

- this is the main open-source Python implementation family associated with DeepAR
- it provides estimator code, data transformations, sampling, and probabilistic forecasting utilities

## Practical Recommendation

For this repository, the cleanest path is:

1. implement our own project-specific DeepAR-style model in PyTorch under `src/models/`
2. use the DeepAR paper for architecture justification
3. use SageMaker and GluonTS as implementation references for windowing, likelihood setup, and default hyperparameters

Based on the completed sweep, keep future DeepAR tuning focused around:

- `hidden_size=64`
- `num_layers` in `2` to `4`
- `context_length` in `24` to `52`
- avoid `8`-layer models unless there is a strong reason to revisit them

## Sources

- DeepAR paper abstract summary: https://www.scixplorer.org/abs/2017arXiv170404110S/abstract
- Amazon SageMaker DeepAR docs: https://docs.aws.amazon.com/en_us/sagemaker/latest/dg/deepar.html
- Amazon SageMaker DeepAR hyperparameters: https://docs.aws.amazon.com/sagemaker/latest/dg/deepar_hyperparameters.html
- GluonTS repository: https://github.com/awslabs/gluonts
