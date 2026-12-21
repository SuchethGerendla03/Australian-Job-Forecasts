"""Settings shared by every script: folder paths and the raw file names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"              # the JSA Excel files, downloaded by hand (see README)
PROCESSED_DIR = ROOT / "data" / "processed"  # tidy CSVs written by clean.py
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"

# Internet Vacancy Index, October 2026 release: jobsandskills.gov.au/data/internet-vacancy-index
OCC_FILE = RAW_DIR / "internet_vacancies_anzsco4_occupations_states_and_territories_-_october_2026.xlsx"
OCC_SHEET = "4 digit 3 month average"        # occupations x states, Mar 2006 onwards

# Forecasting (Step 3). An "origin" is the last month a model is allowed to see; it then forecasts
# the next HORIZON months. Every origin is an October, so each forecast covers Nov - Oct.
HORIZON = 12
CV_ORIGINS = [f"{year}-10-01" for year in range(2016, 2025)]  # Phase 1: 9 folds, Oct 2016 - Oct 2024
TEST_ORIGIN = "2025-10-01"                                    # Phase 2: held-out test, not used to choose features or the main model
FORECAST_ORIGIN = "2026-10-01"                                # Phase 3: the real forecast, Nov 2026 - Oct 2027
ORIGINS = CV_ORIGINS + [TEST_ORIGIN, FORECAST_ORIGIN]

# Tree models: feature families used on top of the base features (see forecast_trees.py).
# "rolling" was removed after the leave-one-family-out test: on the CV folds, LightGBM scored better
# without it in 6 of 9 folds and on the mean (see tables/feature_ablation.csv).
FEATURE_FAMILIES = ["momentum", "seasonal", "group_market"]
