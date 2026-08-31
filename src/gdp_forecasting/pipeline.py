from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


@dataclass(frozen=True, slots=True)
class ForecastResult:
    model: str
    mae: float
    rmse: float
    mape: float
    predictions: pd.DataFrame


def load_annual_series(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    if frame.shape[1] < 2:
        raise ValueError("expected at least year and value columns")

    year_col = frame.columns[0]
    value_col = frame.columns[1]
    years = pd.to_numeric(frame[year_col], errors="raise").astype(int)
    values = pd.to_numeric(frame[value_col], errors="coerce")

    cleaned = pd.DataFrame({"year": years, "value": values}).dropna()
    cleaned = cleaned.drop_duplicates(subset="year", keep="last").sort_values("year")

    if cleaned.empty:
        raise ValueError("no valid observations after cleaning")
    if not cleaned["year"].is_monotonic_increasing:
        raise ValueError("years must be ordered")

    series = pd.Series(
        cleaned["value"].to_numpy(dtype=float),
        index=pd.Index(cleaned["year"].to_numpy(dtype=int), name="year"),
        name=value_col,
    )
    return series


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.where(np.abs(y_true) < 1e-12, np.nan, np.abs(y_true))
    return float(np.nanmean(np.abs((y_true - y_pred) / denominator)) * 100)


def naive_forecast(train: pd.Series, horizon: int = 1) -> np.ndarray:
    return np.repeat(float(train.iloc[-1]), horizon)


def holt_forecast(train: pd.Series, horizon: int = 1) -> np.ndarray:
    model = ExponentialSmoothing(
        train.to_numpy(dtype=float),
        trend="add",
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)
    return np.asarray(model.forecast(horizon), dtype=float)


def arima_forecast(
    train: pd.Series,
    horizon: int = 1,
    order: tuple[int, int, int] = (1, 1, 1),
) -> np.ndarray:
    model = ARIMA(train.to_numpy(dtype=float), order=order).fit()
    return np.asarray(model.forecast(steps=horizon), dtype=float)


def rolling_origin_backtest(
    series: pd.Series,
    forecaster: Callable[[pd.Series, int], np.ndarray],
    model_name: str,
    min_train_size: int = 30,
) -> ForecastResult:
    if len(series) <= min_train_size:
        raise ValueError("series is too short for requested backtest window")

    rows: list[dict[str, float | int]] = []
    for split in range(min_train_size, len(series)):
        train = series.iloc[:split]
        actual = float(series.iloc[split])
        predicted = float(forecaster(train, 1)[0])
        rows.append(
            {
                "year": int(series.index[split]),
                "actual": actual,
                "predicted": predicted,
            }
        )

    predictions = pd.DataFrame(rows)
    actual = predictions["actual"].to_numpy(dtype=float)
    predicted = predictions["predicted"].to_numpy(dtype=float)

    return ForecastResult(
        model=model_name,
        mae=float(mean_absolute_error(actual, predicted)),
        rmse=float(np.sqrt(mean_squared_error(actual, predicted))),
        mape=mape(actual, predicted),
        predictions=predictions,
    )


def compare_models(series: pd.Series, min_train_size: int = 30) -> list[ForecastResult]:
    models: list[tuple[str, Callable[[pd.Series, int], np.ndarray]]] = [
        ("naive", naive_forecast),
        ("holt", holt_forecast),
        ("arima_111", arima_forecast),
    ]
    results = [
        rolling_origin_backtest(series, fn, name, min_train_size=min_train_size)
        for name, fn in models
    ]
    return sorted(results, key=lambda result: result.rmse)


def forecast_future(series: pd.Series, model_name: str, horizon: int) -> pd.DataFrame:
    forecasters: dict[str, Callable[[pd.Series, int], np.ndarray]] = {
        "naive": naive_forecast,
        "holt": holt_forecast,
        "arima_111": arima_forecast,
    }
    if model_name not in forecasters:
        raise ValueError(f"unsupported model: {model_name}")

    values = forecasters[model_name](series, horizon)
    start_year = int(series.index[-1]) + 1
    years = np.arange(start_year, start_year + horizon)
    return pd.DataFrame({"year": years, "forecast": values})


def run(data: Path, output: Path, horizon: int = 5, min_train_size: int = 30) -> None:
    series = load_annual_series(data)
    output.mkdir(parents=True, exist_ok=True)

    results = compare_models(series, min_train_size=min_train_size)
    metrics = pd.DataFrame(
        [
            {
                "model": result.model,
                "mae": result.mae,
                "rmse": result.rmse,
                "mape_pct": result.mape,
            }
            for result in results
        ]
    )
    metrics.to_csv(output / "model_comparison.csv", index=False)

    for result in results:
        result.predictions.to_csv(output / f"backtest_{result.model}.csv", index=False)

    best = results[0]
    future = forecast_future(series, best.model, horizon)
    future.to_csv(output / "future_forecast.csv", index=False)

    print(metrics.to_string(index=False))
    print(f"\nSelected model by RMSE: {best.model}")
    print(future.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Leakage-safe annual GDP forecasting")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--min-train-size", type=int, default=30)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args.data, args.output, horizon=args.horizon, min_train_size=args.min_train_size)


if __name__ == "__main__":
    main()
