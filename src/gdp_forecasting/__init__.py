"""India GDP forecasting package."""

from gdp_forecasting.pipeline import compare_models, load_annual_series, rolling_origin_backtest

__all__ = ["compare_models", "load_annual_series", "rolling_origin_backtest"]
