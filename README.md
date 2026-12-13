# Australian Job Ads Tracker

**Which occupations, states and sectors in Australia are hiring more or less, and where are job ads heading over the next 12 months?**
The forecast compares tree ensembles (LightGBM, XGBoost, CatBoost) with classical time-series models (ETS, SARIMA).

_Work in progress: results will be added once the analysis is complete._

---

## Questions

| # | Question | Type |
|---|---|---|
| Q1 | Which occupations are hiring more or less than a year ago, and than before COVID (2019)? | Descriptive |
| Q2 | Which states are hiring more or less, and which occupations drive the change? | Descriptive |
| Q3 | How are three sectors doing against the job market overall: tech and cloud, energy, and events and venues? | Descriptive |
| Q4 | Where are job ads heading over the next 12 months, and do tree ensembles or time-series models forecast them better? | Forecasting |
| Q5 | *(optional)* Within states, which regions are hiring more or less? | Descriptive |

## Data

Source: Jobs and Skills Australia, [Internet Vacancy Index (IVI)](https://www.jobsandskills.gov.au/data/internet-vacancy-index),
October 2026 release, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The IVI counts new online job ads each month from SEEK, CareerOne and Workforce Australia. Each ad is assigned an
occupation code from **ANZSCO** (Australian and New Zealand Standard Classification of Occupations). The data covers
**Australia only**: ANZSCO is a joint classification, but the counts are Australian.

**Main file: occupations by state.** Used for Q1 to Q4.
- **Coverage:** 351 occupations (4-digit ANZSCO) × 8 states and territories plus the national total, monthly from
  March 2006 to October 2026 (248 months).
- **Layout:** one row per occupation and state, one column per month: `ANZSCO_CODE | ANZSCO_TITLE | state | 2006-03 | … | 2026-10`.
- **Values:** each value is a **3-month moving average**: the month itself plus the two months before it. JSA publishes
  it this way to smooth out noise, because single-month counts for detailed occupations jump around too much to be
  useful.
- **Seasonality:** values are **not seasonally adjusted**, so the usual drop in ads around Christmas is still in the data.
- **Suppressed occupations:** JSA hides 7 occupations completely because their data was "deemed too unreliable". They
  are removed during cleaning. Every remaining occupation has a value for every month.

**Optional file: occupation groups by region.** Used for Q5 only.
- **Coverage:** 48 broad occupation groups × 50 regions (8 capital cities and 42 regions outside them), monthly from
  January 2019 only.
- **Trade-off:** more detail on location, less detail on occupation. JSA cannot publish detailed occupations for small
  regions, because the counts would be too small.
- **Backcasting:** JSA built this series in 2024 and estimated the earlier years backwards to 2019. Regional figures
  cannot be added up to match the national totals.

Download the files into `data/raw/` without renaming them:
- Internet Vacancies, ANZSCO4 Occupations, States and Territories – October 2026
- *(optional)* Internet Vacancies, ANZSCO2 Occupations, GCCSA and SA4 Regions – October 2026

## Method (planned)

1. **Clean** (`clean.py`): reshape the data from one column per month to one row per occupation, state and month;
   remove the total rows and the suppressed occupations; check for duplicates, missing values and negative counts.
2. **Explore** (`explore.py`): answer Q1 to Q3 with year-on-year change, change since 2019, and rankings of the
   occupations, states and sectors that rose or fell most.
3. **Forecast** (`forecast.py`): predict national job ads for each occupation for the next 12 months (November 2026 to
   October 2027), which is about 351 × 12 numbers per model.
   - **Tree ensembles:** LightGBM, XGBoost and CatBoost. One global model is trained on all occupations, using past
     values, recent growth, the month of the year and the forecast horizon.
   - **Time-series models:** ETS and SARIMA. One model is fitted to each occupation's own history.
   - **Baselines:** naive and seasonal naive (same month last year), as a reference point.
   - **Evaluation:** models are tested on past periods they never saw. Forecasts made from October 2023 and October
     2024 are used to choose between models; a forecast made from October 2025 gives the final reported accuracy.
     Accuracy is measured with WAPE (total absolute error as a % of total ads).

## Design decisions

**Why no outside economic data, such as interest rates, GDP or migration?**
Job ads are clearly affected by outside factors: the economy, government investment in particular sectors, and shocks
like COVID. But:
- **Their effect up to today is already in the job-ads history.** If hiring has been slowing for six months, the
  recent trend shows it, and the models use that trend.
- **Unexpected shocks cannot be predicted by any model.** No dataset would have forecast COVID in advance.
- **Outside data only helps when its future values are known.** In the M5 forecasting competition (Walmart sales),
  outside information improved forecasts, but it was information known in advance: planned prices, promotions and
  holidays. Predicting job ads 12 months ahead from interest rates or GDP would require knowing those 12 months ahead,
  so they would need forecasts of their own.

The forecast should therefore be read as **"where job ads are heading if current patterns continue"**, not as a
prediction of the economy.

**Why forecast 12 months ahead?**
- **One full yearly cycle:** 12 months includes the Christmas dip and the new-year rise.
- **Accuracy:** forecasts become less accurate the further ahead they go.
- **Usefulness:** one year is a practical planning horizon for employers and workforce planners.

**Why compare tree ensembles with time-series models?**
The two families work differently:
- **Time-series models** learn from one occupation's own history.
- **Tree ensembles** learn shared patterns across all 351 occupations at once.

The comparison tests which approach works better for this kind of data, and whether either one beats simply copying
last year.

Large forecasting competitions disagree on this. In the M4 competition (100,000 mostly yearly, quarterly and monthly
series), statistical methods and combinations of them did well and pure machine-learning methods did poorly. In M5
(about 42,000 daily Walmart sales series), LightGBM-based global models clearly beat statistical methods. This data
sits between the two: like M4, it has few, smooth, monthly series; like M5, it has related series that move together
with the economy. Which result holds here is an open question.

## Limitations

- **Online ads only (coverage bias).** Some jobs are advertised online far more than others. Office and IT roles are
  almost always posted online; many trade, hospitality and labouring roles are filled by word of mouth or agencies.
  More ads for programmers than for chefs does not mean more demand for programmers.
- **Compare trends, not levels.** Because of coverage bias, an occupation is compared with **itself over time**.
  Across occupations, only percentage changes are compared, never the raw number of ads.
- **Ads are not jobs.** One ad can be for several positions, and some ads are reposted.
- **Coding errors.** Ads are assigned to occupations automatically, and some land in the wrong one. The effect is
  largest for small occupations.
- **Suppressed occupations.** JSA's only stated reason for hiding the 7 occupations is that their data is unreliable.
  A likely explanation (an interpretation, not JSA's statement) is that most of them are rarely hired through public
  job ads:
  - Legislators are elected.
  - Judges and magistrates are appointed.
  - The Defence Force recruits through its own system.
  - Two are vague "Other…" catch-all groups.
- **Smoothed data.** The 3-month average makes changes appear gradually, so sudden turning points show up late in
  both the data and the forecast. It also makes very short-term forecasts look more accurate than they really are,
  because consecutive months share two of their three months.
- **Short regional history.** The optional regional file starts in 2019, and its pre-2024 values are estimates.

## References

- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61
  forecasting methods. *International Journal of Forecasting*, 36(1), 54–74.
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and
  conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.
