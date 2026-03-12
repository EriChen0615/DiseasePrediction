# Literature Review

## Scope

This note summarizes a small set of widely cited, strong-venue papers relevant to FluSight-style disease forecasting. The papers are grouped by modeling approach and practical relevance to this project.

## Forecast Hub And Ensemble Evaluation

### Reich et al. (2019)

Citation:
Reich, N. G., et al. "A collaborative multiyear, multimodel assessment of seasonal influenza forecasting in the United States." PNAS, 2019.

Link:
https://www.pnas.org/doi/10.1073/pnas.1812594116

Approach:
Compares many submitted influenza forecasting models in a forecast-hub setting. The emphasis is on comparative model performance and ensemble behavior rather than introducing one new model class.

Why it matters here:
This is a core influenza forecasting hub paper. It supports the idea that ensemble approaches are strong baselines and that performance must be assessed operationally across many forecast dates and horizons.

### Cramer et al. (2024)

Citation:
Cramer, E. Y., et al. "Evaluation of flu forecasting in the 2021-22 and 2022-23 seasons in the United States." Nature Communications, 2024.

Link:
https://www.nature.com/articles/s41467-024-50601-9

Approach:
Operational evaluation of modern FluSight submissions across participating models and ensemble forecasts.

Why it matters here:
This is the most directly relevant evaluation paper for the current FluSight setting. It tells us which kinds of models performed well and how official evaluation is framed.

## Probabilistic Forecast Evaluation

### Bracher et al. (2021)

Citation:
Bracher, J., et al. "Evaluating epidemic forecasts in an interval format." PLOS Computational Biology, 2021.

Link:
https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008618

Approach:
Develops and motivates weighted interval score and related interval-based evaluation tools for epidemic forecasting.

Why it matters here:
This is the most important scoring paper for probabilistic epidemic forecasts. It is directly relevant if we produce quantile forecasts and want evaluation aligned with FluSight.

### Gneiting and Raftery (2007)

Citation:
Gneiting, T., and Raftery, A. E. "Strictly Proper Scoring Rules, Prediction, and Estimation." Journal of the American Statistical Association, 2007.

Link:
https://www.tandfonline.com/doi/abs/10.1198/016214506000001437

Approach:
Foundational theory paper on proper scoring rules for probabilistic prediction.

Why it matters here:
This is theoretical background rather than a disease forecasting paper, but it explains why proper scoring rules are the right basis for evaluating predictive distributions.

## Neural Global Probabilistic Forecasting

### Salinas et al. (2020)

Citation:
Salinas, D., Flunkert, V., Gasthaus, J., and Januschowski, T. "DeepAR: Probabilistic forecasting with autoregressive recurrent networks." International Journal of Forecasting, 2020.

Link:
https://www.sciencedirect.com/science/article/pii/S0169207019301888

Approach:
Autoregressive recurrent neural network trained globally across many related time series, producing probabilistic forecasts.

Why it matters here:
DeepAR is a standard reference for pooled probabilistic forecasting across many related series, which matches the multi-jurisdiction structure of FluSight.

### Lim et al. (2021)

Citation:
Lim, B., Arik, S. O., Loeff, N., and Pfister, T. "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting." International Journal of Forecasting, 2021.

Link:
https://www.sciencedirect.com/science/article/pii/S0169207021000637

Approach:
Multi-horizon sequence model with attention, static and dynamic covariates, and joint prediction of multiple future steps.

Why it matters here:
This is directly relevant if we want one model to predict horizons 0 to 3 jointly and include exogenous signals or location-level covariates.

## Practical Takeaway

For this project, the literature divides into three functional groups:

- Reich et al. and Cramer et al.: how FluSight-like hubs operate and how models perform in practice
- Bracher et al. and Gneiting and Raftery: how probabilistic forecasts should be evaluated
- Salinas et al. and Lim et al.: candidate global neural model families for multi-horizon forecasting

If we need a minimal reading order, start with:

1. Reich et al. (2019)
2. Bracher et al. (2021)
3. Cramer et al. (2024)
