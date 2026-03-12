# AGENTS

This file guides agentic coding assistants working in this repository.

## Communication Style

**Respond clearly and directly in no more than 2 paragraphs**, unless asked otherwise. Break down big chunk of information and communicate piece-by-piece with explicit confirmation from the user, like an efficient Engineer.

**When asked multiple questions**, answer each question in no more than 2 paragraphs, by first repeating the question in the format "> <question>" and then give your answer.

After discussing experimental results, **ask for user permission before adding those findings to repository documents** such as files under `docs/`.

## Temporary Directory

Use `/extra_data/tmp` as the temporary directory for package/code/data download. Using the home directory will result in NotEnoughSpace error. 

## Cache Directories

Put all caches under `/extra_data/.cache`, not under the home directory.

This includes:
- `XDG_CACHE_HOME=/extra_data/.cache`
- `MPLCONFIGDIR=/extra_data/.cache/matplotlib`
- `TRANSFORMERS_CACHE=/extra_data/.cache/transformers`
- other package-specific caches whenever configurable

## Python Environment

Use the project virtual environment at `/extra_data/disease_prediction/.venv`.

Activate it with:
`source /extra_data/disease_prediction/scripts/activate_env.sh`

For dependency installation:
- use `requirements-analysis.txt` for data analysis work
- use `requirements-train.txt` only when we are ready to install training packages

Do not install `torch`, `transformers`, or other heavy training dependencies unless explicitly needed for the current task.

## Analysis

All codes for analysis should reside under `analysis/`

## Repository Organization

Use the following directory roles by default:

- `src/` for reusable project code
- `analysis/` for experiment scripts, reporting scripts, and notebooks
- `results/` for generated outputs and evaluation artifacts

Within `src/`, prefer:

- `src/data/` for data loading and normalization
- `src/splits/` for train/valid/test split logic and rolling backtest origin generation
- `src/backtesting/` for backtest runners
- `src/metrics/` for evaluation metric implementations
- `src/models/` for model implementations and model interfaces

## FluSight Data Format

For FluSight data only, assume Hubverse-formatted schemas may apply.

In practice this means FluSight files may use standardized hub columns such as:
- `reference_date`
- `target`
- `target_end_date`
- `location`
- `output_type`
- `output_type_id`
- `observation`
- `as_of`

Do not generalize Hubverse assumptions to other datasets in this repository unless explicitly confirmed. Other disease datasets may use different schemas and conventions.

## Evaluation

For FluSight-style forecasting, report:
- `WIS` for probabilistic quantile-based evaluation
- `MSE` for point-forecast accuracy
- `CRPS` when the forecast representation supports a valid full-distribution or sample-based computation
- `logS` when the forecast representation supports a valid log score computation

Do not assume `CRPS` or `logS` can be computed from quantiles alone. They require a full predictive distribution, samples, or a principled discretized probability representation.

## Evaluation

Refer to `docs/evaluation.md` for evaluation metrics.
