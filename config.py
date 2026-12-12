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

# Optional (Q5, regions): only used if the regional question is kept
REGION_FILE = RAW_DIR / "internet_vacancies_anzsco2_occupations_gccsa_and_sa4_regions_-_october_2026.xlsx"
REGION_SHEET = "Averaged"                    # occupation groups x 50 regions, Jan 2019 onwards
