"""Step 1: IVI Excel file -> tidy CSV in data/processed/.

The raw sheet has one row per occupation x state and one column per month (Mar 2006 - Oct 2026).
It is reshaped to one row per occupation, state and month. Values are left exactly as published:
3-month moving averages, not seasonally adjusted. JSA suppresses 7 occupations entirely ('.' in
every cell); they are dropped, together with the 'Australia Total' rows (code 0).
"""
import pandas as pd

from config import OCC_FILE, OCC_SHEET, PROCESSED_DIR


def load_occupations():
    """-> code, occupation, state, month, ads (one row per occupation x state x month)."""
    raw = pd.read_excel(OCC_FILE, sheet_name=OCC_SHEET)
    code = raw["ANZSCO_CODE"].astype(str).str.strip()
    raw = raw[~code.isin([".", "0"])]                     # drop suppressed occupations and totals
    df = raw.melt(id_vars=["ANZSCO_CODE", "ANZSCO_TITLE", "state"], var_name="month", value_name="ads")
    df.columns = ["code", "occupation", "state", "month", "ads"]
    df = df.astype({"code": int, "ads": float})
    df["month"] = pd.to_datetime(df["month"])
    return df.sort_values(["code", "state", "month"]).reset_index(drop=True)


def check(df):
    """Stop if the table is malformed; return how far the 8 states are from the national figure."""
    n_occ, n_areas, n_months = df.code.nunique(), df.state.nunique(), df.month.nunique()
    assert len(df) == n_occ * n_areas * n_months, "every occupation x state must have every month"
    assert not df.duplicated(["code", "state", "month"]).any(), "duplicate rows"
    assert df.ads.notna().all(), "missing values"
    assert (df.ads >= 0).all(), "negative ad counts"
    national = df[df.state == "AUST"].set_index(["code", "month"]).ads
    states = df[df.state != "AUST"].groupby(["code", "month"]).ads.sum()
    return (states - national).abs()


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    occ = load_occupations()
    gap = check(occ)
    occ.to_csv(PROCESSED_DIR / "ads_by_occupation.csv", index=False)
    print(f"{occ.code.nunique()} occupations x {occ.state.nunique()} areas x {occ.month.nunique()} months "
          f"({occ.month.min():%b %Y} to {occ.month.max():%b %Y}) = {len(occ):,} rows")
    print(f"states vs national: largest gap {gap.max():.3f} ads; "
          f"{(gap > 0.01).mean():.1%} of occupation-months differ by more than 0.01")
