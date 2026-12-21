"""Step 3c: score every model's forecasts, choose the main model and save the real forecast.

Each forecast is compared with what JSA later published for that month. The score is WAPE:
    WAPE = sum of |actual - forecast| / sum of actual ads   (in %)
taken over all occupations and months of one forecast, so large occupations count more than tiny ones.
It is reported for two horizon bands:
  - months 1-2:  partly known at the origin, because every value is a 3-month average;
  - months 3-12: genuine forecasting, the headline score.

Phase 1 (the 9 cross-validation origins) chooses the main model: the lowest mean WAPE for months 3-12.
Phase 2 (the test origin) is reported for every model but never changes the choice.
Phase 3: the main model's forecast from the latest origin is saved as the real forecast. SARIMA, the
most accurate model on the test year, is saved next to it as a second opinion: a large gap between
the two marks an uncertain forecast.

Leave-one-family-out test (tree features): LightGBM with every feature family is compared, fold by
fold, with LightGBM retrained without one family. A family is marked "drop" only if the model does
better without it in most of the 9 folds and on the mean. Removing it is then done in config.py.
"""
import numpy as np
import pandas as pd

from config import CV_ORIGINS, FORECAST_ORIGIN, PROCESSED_DIR, TAB_DIR, TEST_ORIGIN

PREDICTION_FILES = ["predictions_ts.csv", "predictions_trees.csv"]   # whichever exist are scored
ABLATION_FILE = "predictions_ablation.csv"
SECOND_OPINION = "SARIMA"                         # published next to the main model's forecast


def load_predictions(names):
    """-> the forecasts in the given files, with the published value (actual) for each forecast month."""
    files = [PROCESSED_DIR / name for name in names if (PROCESSED_DIR / name).exists()]
    pred = pd.concat([pd.read_csv(f, parse_dates=["origin", "month"]) for f in files], ignore_index=True)
    ads = pd.read_csv(PROCESSED_DIR / "ads_by_occupation.csv", parse_dates=["month"])
    actual = ads.loc[ads.state == "AUST", ["code", "month", "ads"]].rename(columns={"ads": "actual"})
    return pred.merge(actual, on=["code", "month"], how="left")


def score(pred):
    """-> WAPE (%) for every model x origin, one column per horizon band."""
    pred = pred.assign(band=np.where(pred.h <= 2, "WAPE h1-2", "WAPE h3-12"),
                       abs_error=(pred.actual - pred.forecast).abs())
    totals = pred.groupby(["model", "origin", "band"])[["abs_error", "actual"]].sum()
    wape = (totals.abs_error / totals.actual * 100).rename("wape")
    return wape.unstack("band").reset_index()


def summarise(folds):
    """-> one row per model: mean and median over the CV folds, then the test score."""
    cv = folds[folds.origin.isin(pd.to_datetime(CV_ORIGINS))]
    assert (cv.groupby("model").origin.nunique() == len(CV_ORIGINS)).all(), "a model is missing CV folds"
    summary = cv.groupby("model")[["WAPE h1-2", "WAPE h3-12"]].agg(["mean", "median"])
    summary.columns = [f"CV {stat} {band[5:]}" for band, stat in summary.columns]
    test = folds[folds.origin == pd.Timestamp(TEST_ORIGIN)].set_index("model")
    summary["Test h1-2"] = test["WAPE h1-2"]
    summary["Test h3-12"] = test["WAPE h3-12"]
    return summary.sort_values("CV mean h3-12").round(1)


def ablation(folds):
    """-> one row per feature family: CV WAPE (months 3-12) with and without it, fold by fold."""
    is_full = folds.model == "LightGBM all families"
    full = folds[is_full].set_index("origin")["WAPE h3-12"]
    rows = []
    for model, group in folds[~is_full].groupby("model"):
        without = group.set_index("origin")["WAPE h3-12"].loc[full.index]
        better = int((without < full).sum())             # folds where dropping the family helped
        drop = better > len(full) / 2 and without.mean() < full.mean()
        rows.append({"family": model.removeprefix("LightGBM without "),
                     "CV mean h3-12 with": round(full.mean(), 2),
                     "CV mean h3-12 without": round(without.mean(), 2),
                     "folds better without": f"{better} of {len(full)}",
                     "decision": "drop" if drop else "keep"})
    return pd.DataFrame(rows)


def real_forecast(pred, winner):
    """-> one row per occupation x month after the latest origin: the main forecast, the second
    opinion, and the gap between them as a % of their average (0 when both forecast no ads)."""
    names = pd.read_csv(PROCESSED_DIR / "ads_by_occupation.csv", usecols=["code", "occupation"]).drop_duplicates()
    models = list(dict.fromkeys([winner, SECOND_OPINION]))             # one column if they are the same
    out = pred[pred.model.isin(models) & (pred.origin == pd.Timestamp(FORECAST_ORIGIN))]
    out = out.pivot(index=["code", "month", "h"], columns="model", values="forecast")[models]
    average = out.mean(axis=1)
    gap = (out[models[-1]] - out[winner]).abs() / average.where(average > 0) * 100
    out = out.round(1).assign(gap_pct=gap.fillna(0).round(1)).reset_index()
    return names.merge(out, on="code", validate="one_to_many")


if __name__ == "__main__":
    TAB_DIR.mkdir(exist_ok=True)
    pred = load_predictions(PREDICTION_FILES)
    past = pred[pred.origin != pd.Timestamp(FORECAST_ORIGIN)]
    assert past.actual.notna().all(), "a scored forecast month has no published value"

    folds = score(past)
    summary = summarise(folds)
    winner = summary.index[0]                         # main model: lowest mean CV WAPE for months 3-12
    forecast = real_forecast(pred, winner)

    folds.round({"WAPE h1-2": 2, "WAPE h3-12": 2}).to_csv(TAB_DIR / "model_scores_by_fold.csv", index=False)
    summary.to_csv(TAB_DIR / "model_scores.csv")
    forecast.to_csv(TAB_DIR / "forecast_2027.csv", index=False)
    print(summary.to_string())
    print(f"\nMain model (chosen on CV only): {winner}. Second opinion: {SECOND_OPINION}. Forecasts for "
          f"{forecast.month.min():%b %Y} - {forecast.month.max():%b %Y} are in tables/forecast_2027.csv")

    if (PROCESSED_DIR / ABLATION_FILE).exists():
        families = ablation(score(load_predictions([ABLATION_FILE])))
        families.to_csv(TAB_DIR / "feature_ablation.csv", index=False)
        print("\nLeave-one-family-out test (LightGBM, CV only):\n" + families.to_string(index=False))
