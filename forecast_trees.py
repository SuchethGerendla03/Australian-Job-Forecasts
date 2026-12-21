"""Step 3b: tree-ensemble forecasts (LightGBM, XGBoost, CatBoost) from every origin.

Only the national rows (state = AUST) are used. Each tree model is one global model for all 351
occupations, trained on a table of questions and answers:
    "standing at month X, what is the change in log(1 + ads) h months later?"   (h = 1..12)
One row per occupation x month X x horizon h. Every feature uses only data up to month X, so the
same table serves every fold; a fold only filters which rows may be used for training.

Base features: level (log ads now), lags 1-12 (each relative to now), target month, horizon, occupation.
Feature families (the final models use those listed in config.FEATURE_FAMILIES):
  - rolling:      6- and 12-month mean, standard deviation, min and max (relative to now)
  - momentum:     3-month vs 12-month average; acceleration (last 3 months' growth minus the 3 before)
  - seasonal:     how far the target month usually sits from its year's average for this occupation,
                  averaged over the complete years before month X
  - group_market: major group (first digit of the code), and the 3- and 12-month growth of that
                  group's total ads and of the whole market's total ads
(Growth over the last 3 and 12 months is not a separate feature: it equals minus lag 3 and lag 12.)

Training rows are kept only if their answer month is on or before the origin. The models minimise
absolute error weighted by each row's ad count, which is the same quantity WAPE measures. Default
hyperparameters are used. The forecast is the origin's ads x exp(predicted change), floored at 0.

Leave-one-family-out test: on the cross-validation origins only, LightGBM is trained with all four
families, then once without each. It always starts from all four, whatever config.py lists, so the
test can be reproduced after a family is dropped. Its forecasts go to a separate file.
Outputs: data/processed/predictions_trees.csv and data/processed/predictions_ablation.csv.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

from config import CV_ORIGINS, FEATURE_FAMILIES, HORIZON, ORIGINS, PROCESSED_DIR

RUN_ABLATION = True       # set to False to skip the leave-one-family-out runs

BASE = ["level"] + [f"lag_{k}" for k in range(1, 13)] + ["target_month", "h", "code"]
FAMILIES = {
    "rolling": [f"{stat}_{w}" for w in (6, 12) for stat in ("mean", "std", "min", "max")],
    "momentum": ["fast_vs_slow", "acceleration"],
    "seasonal": ["seasonal_profile"],
    "group_market": ["major_group", "group_growth_3", "group_growth_12", "market_growth_3", "market_growth_12"],
}
CATEGORICAL = ["code", "major_group"]


def load_national():
    """-> table with one row per month and one column per occupation code (national ads)."""
    df = pd.read_csv(PROCESSED_DIR / "ads_by_occupation.csv", parse_dates=["month"])
    return df[df.state == "AUST"].pivot(index="month", columns="code", values="ads").asfreq("MS")


def month_features(wide):
    """-> one row per month X x occupation, with every feature that does not depend on h."""
    log = np.log1p(wide)
    feats = {"level": log}
    for k in range(1, 13):
        feats[f"lag_{k}"] = log.shift(k) - log
    for w in (6, 12):
        window = log.rolling(w)
        feats[f"mean_{w}"] = window.mean() - log
        feats[f"std_{w}"] = window.std()
        feats[f"min_{w}"] = window.min() - log
        feats[f"max_{w}"] = window.max() - log
    feats["fast_vs_slow"] = log.rolling(3).mean() - log.rolling(12).mean()
    feats["acceleration"] = (log - log.shift(3)) - (log.shift(3) - log.shift(6))

    major = wide.columns // 1000                                   # first digit of the 4-digit code
    group = np.log1p(wide.T.groupby(major).sum().T)                # log total ads per major group
    market = np.log1p(wide.sum(axis=1))                            # log total ads, all occupations
    for k in (3, 12):
        feats[f"group_growth_{k}"] = (group - group.shift(k))[major].set_axis(wide.columns, axis=1)
        feats[f"market_growth_{k}"] = pd.DataFrame({c: market - market.shift(k) for c in wide.columns})
    feats["major_group"] = pd.DataFrame({c: c // 1000 for c in wide.columns}, index=wide.index)

    table = pd.concat({name: f.stack() for name, f in feats.items()}, axis=1)
    return table.rename_axis(["month", "code"]).reset_index()


def seasonal_profiles(wide):
    """-> for each year Y, occupation and calendar month: the average gap between that month and
    its year's mean (in log ads), over the complete years before Y. Uses only past years."""
    log = np.log1p(wide)
    full_years = log.groupby(log.index.year).filter(lambda g: len(g) == 12)
    gap = full_years - full_years.groupby(full_years.index.year).transform("mean")
    gap = gap.set_index([gap.index.year, gap.index.month]).rename_axis(["year", "target_month"])
    by_year = gap.stack().rename("gap").unstack(["target_month", "code"])
    years = range(by_year.index.min(), log.index.year.max() + 1)
    past_mean = by_year.reindex(years).expanding().mean().shift(1)    # years strictly before Y
    out = past_mean.stack(["target_month", "code"]).rename("seasonal_profile")
    return out.rename_axis(["year", "target_month", "code"]).reset_index()


def build_table(wide):
    """-> one row per month X x occupation x horizon h, with features, target and answer month."""
    base = month_features(wide)
    log = np.log1p(wide)
    rows = []
    for h in range(1, HORIZON + 1):
        part = base.copy()
        part["h"] = h
        part["answer_month"] = part.month + pd.DateOffset(months=h)
        change = (log.shift(-h) - log).stack().rename("target")
        part = part.merge(change.rename_axis(["month", "code"]).reset_index(), on=["month", "code"])
        rows.append(part)
    table = pd.concat(rows, ignore_index=True)
    table["target_month"] = table.answer_month.dt.month
    table["year"] = table.month.dt.year
    table = table.merge(seasonal_profiles(wide), on=["year", "target_month", "code"], how="left")
    table = table[table.lag_12.notna()]                       # needs a full year of history
    for col in CATEGORICAL:
        table[col] = table[col].astype("category")
    return table.reset_index(drop=True)


def make_model(name):
    """Default settings; only the loss (absolute error, matching WAPE) and categories are set."""
    if name == "LightGBM":
        return lgb.LGBMRegressor(objective="l1", random_state=0, verbose=-1)
    if name == "XGBoost":
        return xgb.XGBRegressor(objective="reg:absoluteerror", tree_method="hist",
                                enable_categorical=True, random_state=0)
    return CatBoostRegressor(loss_function="MAE", random_seed=0, verbose=0)


def forecast_origin(table, origin, name, features):
    """Train one model on rows answered by the origin; forecast the 12 months after it."""
    origin = pd.Timestamp(origin)
    train = table[(table.answer_month <= origin) & table.target.notna()]
    assert train.answer_month.max() <= origin, "a training answer lies after the origin"
    test = table[table.month == origin]
    assert len(test) == table.code.nunique() * HORIZON, "missing forecast rows at the origin"

    X_train, X_test = train[features], test[features]
    if name == "CatBoost":                                   # CatBoost takes categories as plain integers
        cats = [c for c in CATEGORICAL if c in features]
        X_train, X_test = X_train.astype({c: int for c in cats}), X_test.astype({c: int for c in cats})
        model = make_model(name).set_params(cat_features=cats)
    else:
        model = make_model(name)
    model.fit(X_train, train.target, sample_weight=np.expm1(train.level))

    change = model.predict(X_test)
    return pd.DataFrame({"origin": origin, "model": name, "code": test.code.astype(int).to_numpy(),
                         "month": test.answer_month.to_numpy(), "h": test.h.to_numpy(),
                         "forecast": np.clip(np.expm1(test.level + change), 0, None)})


def check(pred, n_runs, n_codes):
    """Stop if any forecast is missing, impossible or not strictly after its origin."""
    assert len(pred) == n_runs * n_codes * HORIZON, "missing forecasts"
    assert np.isfinite(pred.forecast).all(), "missing or infinite forecasts"
    assert (pred.forecast >= 0).all(), "negative forecasts"
    assert (pred.month > pred.origin).all(), "a forecast month is not after its origin"


if __name__ == "__main__":
    wide = load_national()
    table = build_table(wide)
    features = BASE + [f for family in FEATURE_FAMILIES for f in FAMILIES[family]]
    print(f"training table: {len(table):,} rows x {len(features)} features")

    parts = []
    for name in ["LightGBM", "XGBoost", "CatBoost"]:
        start = time.time()
        parts += [forecast_origin(table, origin, name, features) for origin in ORIGINS]
        print(f"{name}: {len(ORIGINS)} origins done in {time.time() - start:.0f} s")
    pred = pd.concat(parts, ignore_index=True)
    check(pred, 3 * len(ORIGINS), wide.shape[1])
    pred.to_csv(PROCESSED_DIR / "predictions_trees.csv", index=False)

    if RUN_ABLATION:
        everything = BASE + [f for family in FAMILIES for f in FAMILIES[family]]
        variants = {"LightGBM all families": everything}
        for family in FAMILIES:
            variants[f"LightGBM without {family}"] = [f for f in everything if f not in FAMILIES[family]]
        parts = []
        for label, columns in variants.items():
            runs = [forecast_origin(table, origin, "LightGBM", columns) for origin in CV_ORIGINS]
            parts += [run.assign(model=label) for run in runs]
            print(f"family test, {label}: done")
        ablation = pd.concat(parts, ignore_index=True)
        check(ablation, len(variants) * len(CV_ORIGINS), wide.shape[1])
        ablation.to_csv(PROCESSED_DIR / "predictions_ablation.csv", index=False)
    print(f"{len(pred):,} tree forecasts saved")
