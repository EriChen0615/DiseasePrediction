# Persistence Baseline

## Summary

For this project, the relevant persistence-style baseline is the modern FluSight hospitalization baseline described in Cramer et al. and the CDC FluSight evaluation pages.

This should not be confused with the historical baseline used in Reich et al. (2019), which is a seasonal historical-average baseline rather than a carry-forward persistence model.

## Relevant Paper Distinction

### Reich et al. (2019)

Reich et al. use a different baseline concept. Their baseline is based on historical seasonal averages and does not update using the most recent observation.

Practical implication:

- Reich is important for hub forecasting context and ensemble results
- Reich is not the paper to replicate if we want a last-value persistence baseline

## Cramer / CDC Persistence Baseline

For the current FluSight-style hospitalization task, the relevant baseline is a persistence model.

Key implementation details described in the literature:

- the forecast median is the observed value from the previous week
- the same forecast median is used for all short horizons
- uncertainty is estimated from historical one-week differences

Quoted implementation details:

- Cramer et al. state that the baseline uses the previous week’s observed target as the median forecast
- Cramer et al. state that the same median forecast is used for horizons 1 through 4
- Cramer et al. state that uncertainty around the median is generated from positive and negative one-week differences

CDC summary language:

- median incidence equal to that of the last week
- uncertainty based on observation noise

## Practical Interpretation For Our Project

For a location with latest observed hospitalization count `y_t`, the persistence baseline center is:

- horizon 0: `y_t`
- horizon 1: `y_t`
- horizon 2: `y_t`
- horizon 3: `y_t`

Probabilistic uncertainty should then be built from historical week-to-week changes or forecast residual noise, following the Cramer / CDC description.

## What We Should Replicate

If our goal is literature-aligned replication, we should implement:

1. Last observed value as the forecast median
2. The same median across all FluSight short horizons
3. Horizon-dependent uncertainty derived from empirical one-week differences or observation noise

## Sources

- Reich et al. (2019): https://www.pnas.org/doi/10.1073/pnas.1812594116
- Cramer et al. (2024): https://www.nature.com/articles/s41467-024-50601-9
- CDC FluSight evaluation: https://www.cdc.gov/flu-forecasting/evaluation/2024-2025-report.html
