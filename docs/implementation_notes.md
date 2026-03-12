# Implementation Notes

## Reuse Strategy

The FluSight and Hubverse ecosystem already provides strong reference implementations and conventions, mostly in R:

- `hubData` for Hubverse data access
- `hubValidations` for submission validation
- `scoringutils` as the reference metric specification for interval score, WIS, CRPS, and log score

For this project, the plan is:

1. Build the main training and evaluation pipeline in Python under `src/`
2. Treat Hubverse schemas and local FluSight config files as the source of truth for task structure
3. Treat `scoringutils` as the reference implementation to validate our Python metric outputs on small fixtures when needed
4. Keep analysis and reporting scripts under `analysis/`
5. Write generated artifacts under `results/`

## First Build Target

The first end-to-end milestone is:

- load FluSight hospitalization truth data
- construct the fixed seasonal split
- build rolling forecast origins
- run the persistence baseline
- report `WIS` and `MSE`
