"""Step 3a: time-series forecasts (ETS and SARIMA) from every origin.

Only the national rows (state = AUST) are used: 351 occupations, one monthly series each.
For each origin in config.ORIGINS, every model sees the months up to and including the origin
and forecasts the next 12 months, one occupation at a time:
  - ETS:    level + damped trend + yearly seasonality (Holt-Winters).
  - SARIMA: SARIMA(1,1,1)(0,1,1)12, one fixed order for every occupation.
Both are fitted to log(1 + ads), so seasonal swings scale with the occupation's size;
their forecasts are converted back to ads and floored at 0.
The forecasts are written to data/processed/predictions_ts.csv and scored by evaluate.py.
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import HORIZON, ORIGINS, PROCESSED_DIR


def load_national():
    """-> table with one row per month and one column per occupation code (national ads)."""
    df = pd.read_csv(PROCESSED_DIR / "ads_by_occupation.csv", parse_dates=["month"])
    wide = df[df.state == "AUST"].pivot(index="month", columns="code", values="ads")
    return wide.asfreq("MS")                          # marks the index as monthly for statsmodels


def ets(y):
    model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12)
    return model.fit().forecast(HORIZON).to_numpy()


def sarima(y):
    model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
    return model.fit(disp=False).forecast(HORIZON).to_numpy()


def fit_one(y, model):
    """Fit one model to one occupation's history (ads) and return its 12 forecasts in ads."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")               # statsmodels warns when a fit converges slowly
        log_forecast = model(np.log1p(y))
    return np.clip(np.expm1(log_forecast), 0, None)


def forecast_origin(wide, origin):
    """-> one row per model x occupation x forecast month, using only data up to the origin."""
    history = wide.loc[:origin]
    months = pd.date_range(history.index[-1], periods=HORIZON + 1, freq="MS")[1:]
    forecasts = {}
    for name, model in [("ETS", ets), ("SARIMA", sarima)]:
        # the 351 occupations are independent fits, so they run in parallel on all CPU cores
        columns = Parallel(n_jobs=-1)(delayed(fit_one)(history[code], model) for code in history.columns)
        forecasts[name] = np.column_stack(columns)

    parts = []
    for name, values in forecasts.items():
        part = pd.DataFrame(values, index=months, columns=history.columns)
        part = part.rename_axis("month").reset_index()
        part.insert(1, "h", np.arange(1, HORIZON + 1))
        part = part.melt(id_vars=["month", "h"], var_name="code", value_name="forecast")
        part.insert(0, "model", name)
        parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result.insert(0, "origin", pd.Timestamp(origin))
    return result


def check(pred, wide):
    """Stop if any forecast is missing, impossible or not strictly after its origin."""
    n_models = pred.model.nunique()
    assert len(pred) == len(ORIGINS) * n_models * wide.shape[1] * HORIZON, "missing forecasts"
    assert np.isfinite(pred.forecast).all(), "missing or infinite forecasts"
    assert (pred.forecast >= 0).all(), "negative forecasts"
    assert (pred.month > pred.origin).all(), "a forecast month is not after its origin"


if __name__ == "__main__":
    wide = load_national()
    parts = []
    for origin in ORIGINS:
        start = time.time()
        parts.append(forecast_origin(wide, origin))
        print(f"origin {origin[:7]}: done in {time.time() - start:.0f} s")
    pred = pd.concat(parts, ignore_index=True)
    pred = pred[["origin", "model", "code", "month", "h", "forecast"]]
    check(pred, wide)
    pred.to_csv(PROCESSED_DIR / "predictions_ts.csv", index=False)
    print(f"{pred.model.nunique()} models x {len(ORIGINS)} origins x {wide.shape[1]} occupations "
          f"x {HORIZON} months = {len(pred):,} forecasts")
