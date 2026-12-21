"""Step 3d: why the tree ensembles did worse than the time-series models in the test year.

Prints and saves the evidence behind the "Why the time-series models did better" section of the README:
  - bias:          total forecast vs total actual ads for months 3-12, per model and origin;
  - market growth: the whole market's growth before each origin, and what happened next;
  - similar falls: how often earlier falls of a similar size were followed by another fall;
  - growth test:   LightGBM and XGBoost forecast the test year again with the market-growth features
                   set to zero (no growth). Training is unchanged; only the inputs at the origin differ.
Run it after forecast_ts.py and forecast_trees.py. It explains the results and changes no model choice.
"""
import pandas as pd

from config import CV_ORIGINS, FEATURE_FAMILIES, TAB_DIR, TEST_ORIGIN
from evaluate import PREDICTION_FILES, load_predictions, score
from forecast_trees import BASE, FAMILIES, build_table, forecast_origin, load_national

GROWTH = ["market_growth_3", "market_growth_12"]


def bias(pred):
    """-> total forecast minus total actual, as a % of actual (months 3-12), per origin and model."""
    totals = pred[pred.h >= 3].groupby(["origin", "model"])[["forecast", "actual"]].sum()
    return ((totals.forecast / totals.actual - 1) * 100).unstack("model").round(1)


def market_growth(wide, origins):
    """-> growth (%) of total national ads over the 12 and 3 months before each origin, and the 12 after."""
    total = wide.sum(axis=1)
    rows = []
    for origin in pd.to_datetime(origins):
        change = lambda start, end: (total[end] / total[start] - 1) * 100
        rows.append({"origin": origin,
                     "last 12 months": change(origin - pd.DateOffset(months=12), origin),
                     "last 3 months": change(origin - pd.DateOffset(months=3), origin),
                     "next 12 months": change(origin, origin + pd.DateOffset(months=12))})
    return pd.DataFrame(rows).set_index("origin").round(1)


def after_similar_falls(wide, low=-15, high=-5):
    """-> after earlier 12-month falls of 5% to 15%: in how many months was the market lower a year later?"""
    total = wide.loc[:TEST_ORIGIN].sum(axis=1)               # only what was known at the test origin
    last = (total / total.shift(12) - 1) * 100
    following = (total.shift(-12) / total - 1) * 100
    similar = following[last.between(low, high) & following.notna()]
    return pd.DataFrame({"similar months": [len(similar)], "lower a year later": [int((similar < 0).sum())],
                         "share (%)": [round((similar < 0).mean() * 100)]}).set_index("similar months")


def no_growth_test(table, wide):
    """-> test-year WAPE (months 3-12) with the real market growth, and with it set to zero."""
    features = BASE + [f for family in FEATURE_FAMILIES for f in FAMILIES[family]]
    flat = table.copy()
    flat.loc[flat.month == pd.Timestamp(TEST_ORIGIN), GROWTH] = 0
    # those rows are never used for training: their answers lie after the origin
    actual = wide.stack().rename("actual").rename_axis(["month", "code"]).reset_index()
    rows = {}
    for name in ["LightGBM", "XGBoost"]:
        for label, data in [("as published", table), ("market growth set to 0", flat)]:
            pred = forecast_origin(data, TEST_ORIGIN, name, features).merge(actual, on=["month", "code"])
            rows.setdefault(name, {})[label] = score(pred)["WAPE h3-12"].iloc[0]
    return pd.DataFrame(rows).T.rename_axis("model").round(1)


if __name__ == "__main__":
    TAB_DIR.mkdir(exist_ok=True)
    wide = load_national()
    origins = CV_ORIGINS[-3:] + [TEST_ORIGIN]
    pred = load_predictions(PREDICTION_FILES)

    tables = {"diagnosis_bias": bias(pred[pred.origin.isin(pd.to_datetime(origins))]),
              "diagnosis_market_growth": market_growth(wide, origins),
              "diagnosis_similar_falls": after_similar_falls(wide),
              "diagnosis_no_growth_test": no_growth_test(build_table(wide), wide)}
    for name, result in tables.items():
        result.to_csv(TAB_DIR / f"{name}.csv")
        print(f"\n{name}\n{result.to_string()}")
