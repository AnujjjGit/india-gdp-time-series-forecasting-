# India GDP Time-Series Forecasting

[![CI](https://github.com/AnujjjGit/india-gdp-time-series-forecasting-/actions/workflows/ci.yml/badge.svg)](https://github.com/AnujjjGit/india-gdp-time-series-forecasting-/actions/workflows/ci.yml)

A modernized forecasting project built from my original India macroeconomic time-series analysis. The original work explored GDP together with agriculture, manufacturing, and industrial indicators. This version upgrades the engineering and evaluation layer: reproducible data loading, rolling-origin backtesting, baseline comparison, explicit forecast metrics, and CI-tested code.

**Stack:** Python 3.11+ · pandas · NumPy · statsmodels · scikit-learn · matplotlib · pytest · Ruff

**Historical source window in the original project:** 1961–2021. This repository treats that dataset as a reproducible historical study; it does **not** present a 2021-vintage model as a current 2026 macroeconomic forecast.

---

## Why modernize the original project?

A time-series project is only as credible as its validation. Random train/test splits are inappropriate because they let the future influence the past. The upgraded pipeline therefore evaluates models using **expanding-window / rolling-origin backtesting** and always benchmarks them against a simple naive forecast.

```mermaid
flowchart LR
    A[Historical GDP series] --> B[Clean + validate chronology]
    B --> C[Rolling-origin splits]
    C --> D1[Naive baseline]
    C --> D2[Exponential smoothing]
    C --> D3[ARIMA]
    D1 --> E[MAE / RMSE / MAPE]
    D2 --> E
    D3 --> E
    E --> F[Select only if it beats baseline]
    F --> G[Forecast + uncertainty interval]
```

## Data included

The original study used annual series for:

- **GDP (current US$)**
- **Agricultural land (sq. km)**
- **Manufacturing value added (% of GDP)**
- **Industry including construction (% of GDP)**

The raw CSVs are preserved under `data/raw/` so the analytical history remains inspectable.

## Modeling standard

The modern pipeline compares three levels of complexity:

1. **Naive last-value baseline** — the minimum model a forecast should beat.
2. **Holt exponential smoothing** — useful for persistent level/trend behavior.
3. **ARIMA** — configurable autoregressive/integrated/moving-average model.

The repository does not claim that the most complex model is automatically best. Model selection is based on **out-of-sample backtest performance**, stability, residual behavior, and interpretability.

## Rolling-origin backtesting

For an annual series, one favorable holdout can be misleading. The backtester repeatedly trains only on information available up to year `t` and predicts the next observation:

```text
1961 ... 2005 -> predict 2006
1961 ... 2006 -> predict 2007
1961 ... 2007 -> predict 2008
...
```

This approximates how the model would actually have been used over time and makes leakage much harder.

## Run the project

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

python -m gdp_forecasting.pipeline \
  --data data/raw/gdp.csv \
  --horizon 5 \
  --output outputs
```

The command writes:

- backtest predictions
- model-comparison metrics
- future point forecasts
- forecast intervals where supported

## Repository structure

```text
data/raw/                 original historical CSVs
src/gdp_forecasting/      reusable forecasting/backtest code
tests/                    deterministic tests on synthetic series
legacy/                   original-project lineage/docs
outputs/                  generated locally; not committed by default
.github/workflows/ci.yml  lint + test gate
```

## What I would add for a current macro forecast

A production-grade 2026 forecasting exercise should not simply extend this historical dataset. I would first refresh and version the data from authoritative sources, then add:

- constant-price / real GDP alongside current-dollar GDP
- inflation and exchange-rate variables
- quarterly frequency where economically justified
- exogenous indicators with release-date-aware alignment
- structural-break analysis around major shocks
- prediction-interval calibration
- model monitoring as new releases arrive

The key issue is **vintage correctness**: macroeconomic data is revised, so a serious real-time forecasting system should preserve what was actually known at each historical forecast date.

## Project lineage

This repository is an engineering upgrade of my earlier undergraduate forecasting project. The original notebook, sector data, and PDF report remain visible in the archive repository rather than being erased or presented as newly created work.

Original archive: [AnujjGithub/Forecasting-GDP-India](https://github.com/AnujjGithub/Forecasting-GDP-India)

## What this project demonstrates

The point of the modernization is not to make an old forecast look newer. It demonstrates a more mature forecasting workflow: **chronological validation, baseline discipline, reproducibility, uncertainty, and explicit separation between historical research and a current production forecast.**
