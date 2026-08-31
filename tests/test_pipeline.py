from pathlib import Path

import numpy as np
import pandas as pd

from gdp_forecasting.pipeline import load_annual_series, naive_forecast, rolling_origin_backtest


def test_load_annual_series_orders_years(tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    pd.DataFrame({"Year": [2002, 2000, 2001], "GDP": [3.0, 1.0, 2.0]}).to_csv(path, index=False)
    series = load_annual_series(path)
    assert series.index.tolist() == [2000, 2001, 2002]
    assert series.tolist() == [1.0, 2.0, 3.0]


def test_naive_forecast_repeats_last_value() -> None:
    series = pd.Series([10.0, 12.0, 15.0], index=[2020, 2021, 2022])
    prediction = naive_forecast(series, horizon=3)
    assert np.allclose(prediction, [15.0, 15.0, 15.0])


def test_rolling_origin_backtest_has_no_future_leakage() -> None:
    series = pd.Series(np.arange(1.0, 11.0), index=np.arange(2000, 2010))
    result = rolling_origin_backtest(series, naive_forecast, "naive", min_train_size=5)
    assert result.predictions["year"].tolist() == [2005, 2006, 2007, 2008, 2009]
    assert result.predictions.iloc[0]["predicted"] == 5.0
    assert result.predictions.iloc[0]["actual"] == 6.0
