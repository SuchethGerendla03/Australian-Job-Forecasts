# Australian Job Ads Tracker

**Which occupations and states in Australia are hiring more or less, where are job ads heading over the next 12 months, and do tree ensembles or time-series models forecast them better?**

The project tracks and forecasts monthly job ads for 351 occupations, using 20 years of public data. It compares tree
ensembles (LightGBM, XGBoost, CatBoost) with classical time-series models (ETS, SARIMA), and looks into why the two
disagreed in the test year.

**Main findings**
- **Job ads are steady over the past year but well above 2019.** The national total in October 2026 is 0.7% lower than a
  year earlier and 22% higher than in October 2019.
- **The change is uneven.** Ads for doctors rose the most over the year, while ads for software programmers and several
  teaching and childcare occupations fell by about a fifth or more. Western Australia grew the most of any state.
- **Neither model family wins clearly.** ETS has the lowest mean error in cross-validation (15.3%, against 15.4% for
  LightGBM), while the trees are more accurate in a typical year (median of about 10%, against 12.5% to 14%).
- **In the test year, the time-series models did better.** The trees expected the market's fall to continue, but it
  levelled off.
- **The forecast for November 2026 to October 2027 is a further fall in total job ads:** −7.7% (ETS) or −4.4% (SARIMA).
  Both are smaller than the models' typical error, so the size of the fall is uncertain.

---

## Data

Source: Jobs and Skills Australia, [Internet Vacancy Index (IVI)](https://www.jobsandskills.gov.au/data/internet-vacancy-index),
October 2026 release, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The IVI counts new online job ads each month from SEEK, CareerOne and Workforce Australia. Each ad is assigned an
occupation code from **ANZSCO** (Australian and New Zealand Standard Classification of Occupations). The data covers
**Australia only**: ANZSCO is a joint classification, but the counts are Australian.

**Main file: occupations by state.** The forecasts use its national rows; the state
comparison uses the rest.
- **Coverage:** 351 occupations (4-digit ANZSCO) × 8 states and territories plus the national total, monthly from
  March 2006 to October 2026 (248 months).
- **Layout:** one row per occupation and state, one column per month: `ANZSCO_CODE | ANZSCO_TITLE | state | 2006-03 | … | 2026-10`.
- **Values:** each value is a **3-month moving average**: the month itself plus the two months before it. JSA publishes
  it this way to smooth out noise, because single-month counts for detailed occupations jump around too much to be
  useful.
- **Seasonality:** values are **not seasonally adjusted**, so the usual drop in ads around Christmas is still in the data.
- **Suppressed occupations:** JSA hides 7 occupations completely because their data was "deemed too unreliable". They
  are removed during cleaning. Every remaining occupation has a value for every month.

Download this file into `data/raw/` without renaming it:
- Internet Vacancies, ANZSCO4 Occupations, States and Territories – October 2026

## Method

1. **Clean** (`clean.py`): reshape the data from one column per month to one row per occupation, state and month;
   remove the total rows and the suppressed occupations; check for duplicates, missing values and negative counts.
2. **Forecast**: predict national job ads for each of the 351 occupations for the next 12 months. All models work on
   log(1 + ads).
   - **Time-series models** (`forecast_ts.py`): ETS (damped trend, yearly seasonality) and SARIMA(1,1,1)(0,1,1)12. One
     model is fitted to each occupation's own history.
   - **Tree ensembles** (`forecast_trees.py`): LightGBM, XGBoost and CatBoost with default settings. One global model is
     trained on all occupations to predict the change in ads 1 to 12 months ahead.
3. **Evaluate** (`evaluate.py`): score every model, choose the main one and save the final forecast.
4. **Diagnose** (`diagnose.py`): test why the trees did worse than the time-series models in the test year.

**Features used by the trees (24)**

| Group | Features |
|---|---|
| Base | ads now, ads 1 to 12 months ago (relative to now), target month, months ahead, occupation |
| Momentum | 3-month vs 12-month average; whether growth is speeding up or slowing down |
| Seasonal profile | how far the target month usually sits from the yearly average for that occupation |
| Group and market | major occupation group; 3- and 12-month growth of that group and of the whole market |

A fifth group, rolling statistics (6- and 12-month mean, standard deviation, minimum and maximum), was tested and
removed: LightGBM scored better without it in 6 of the 9 validation years. The differences between feature groups are
small (0.1 to 0.3 points), and the test was run on LightGBM only.

**How the models are tested**

| Phase | Trained on data up to | Forecast period | Purpose |
|---|---|---|---|
| Cross-validation | October of each year, 2016 to 2024 (9 folds) | the following 12 months | choose features and the main model |
| Held-out test | October 2025 | Nov 2025 – Oct 2026 | check the models on a year not used to choose them |
| Final forecast | October 2026 | Nov 2026 – Oct 2027 | the published forecast |

- **No future data:** each model sees only the months up to the forecast date. For the trees, a training row is used
  only if its *answer* month is also on or before that date.
- **Measure:** WAPE, the total absolute error as a % of total ads. Lower is better.
- **Headline score:** months 3 to 12. Months 1 and 2 are scored separately, because each value is a 3-month average
  and part of the answer is already known.

## Results: where hiring has changed

October 2026 is compared with October 2025 and with October 2019, the last October before COVID. Comparing the same month
avoids seasonal effects. The figures are calculated directly from the cleaned data; no model is involved.

### Occupations

- **Over the past year, slightly more occupations fell than rose:** 191 had fewer ads and 154 had more.
- **Compared with 2019, most are higher:** 259 of the 351 occupations have more ads, and 91 have fewer.

The largest percentage changes, among occupations with at least 500 ads in either month:

| Compared with | Rose the most | Fell the most |
|---|---|---|
| October 2025 | General practitioners and resident medical officers (+39%); industrial, mechanical and production engineers (+30%); bank workers (+30%); drillers, miners and shot firers (+25%) | Early childhood teachers (−26%); secondary school teachers (−22%); database and systems administrators and ICT security specialists (−21%); real estate sales agents (−20%); child carers (−20%); software programmers (−19%) |
| October 2019 | General practitioners and resident medical officers (+439%); primary school teachers (+282%); audiologists and speech pathologists (+144%); delivery drivers (+134%) | Personal assistants (−68%); software programmers (−54%); graphic and web designers (−45%); ICT support and test engineers (−44%) |

- **Technology roles are down on both comparisons.** Software programmers went from about 6,100 ads in October 2019 to
  3,500 in October 2025 and 2,800 in October 2026.
- **Teaching and childcare fell over the year but remain above 2019.** Ads for child carers, for example, are down 20% on
  last year and up 52% on 2019.
- **Read the largest rises since 2019 with care.** Some may partly reflect more employers advertising online, not only
  more hiring (see Limitations).

### States and territories

| State or territory | vs Oct 2025 | vs Oct 2019 | Largest rises over the year | Largest falls over the year |
|---|---|---|---|---|
| WA | +6.5% | +70% | sales assistants, civil engineers | child carers, early childhood teachers |
| SA | +2.0% | +82% | sales assistants, commercial cleaners | registered nurses, general clerks |
| VIC | −1.1% | −3% | doctors, registered nurses | general clerks, child carers |
| QLD | −1.8% | +56% | doctors, forklift drivers | general clerks, child carers |
| TAS | −2.0% | +77% | doctors, bar attendants and baristas | general clerks, registered nurses |
| NSW | −2.6% | +4% | doctors, registered nurses | general clerks, software programmers |
| ACT | −4.3% | −26% | inspectors and regulatory officers, doctors | sales assistants, database administrators and ICT security specialists |
| NT | −8.5% | +63% | medical imaging professionals, bank workers | general clerks, welfare and community arts workers |

The rises and falls are ranked by the change in the number of ads. "Doctors" means general practitioners and resident
medical officers.

- **Only WA and SA grew over the year.** WA added about 1,800 ads, more than any other state, and the growth was spread
  across retail, engineering, trades and transport.
- **General clerks explain much of the fall elsewhere.** They had the largest fall of any occupation nationally (about
  1,300 fewer ads) and in five of the six states and territories that declined.
- **The growth since 2019 is outside the two largest states.** NSW is only 4% above 2019 and Victoria is 3% below it,
  while Queensland, SA, WA, Tasmania and the NT are 56% to 82% higher.

## Results: tree ensembles vs time-series models

WAPE (%) for months 3 to 12, lower is better:

| Model | Family | CV mean | CV median | Test year |
|---|---|---|---|---|
| ETS | Time series | **15.3** | 14.0 | 10.5 |
| LightGBM | Trees | 15.4 | **9.5** | 12.6 |
| CatBoost | Trees | 15.9 | 10.2 | 12.1 |
| XGBoost | Trees | 16.0 | 9.6 | 13.5 |
| SARIMA | Time series | 16.5 | 12.5 | **8.8** |

- **On average, the two families are practically tied.** ETS has the lowest mean error, but only 0.1 points ahead of
  LightGBM.
- **In a typical year, the trees are more accurate:** their median error is about 10%, against 12.5% to 14% for the
  time-series models.
- **In the test year, the time-series models are more accurate:** both beat all three tree ensembles.
- **For months 1 and 2, the time-series models are also ahead:** a mean error of 4.8% to 4.9%, against 5.9% to 6.2%.

Scores by year (the best model in each year is in bold):

| Forecast made in | ETS | SARIMA | LightGBM | XGBoost | CatBoost |
|---|---|---|---|---|---|
| Oct 2016 | 10.2 | 10.0 | 8.9 | 9.4 | **8.8** |
| Oct 2017 | 7.6 | 7.4 | 6.4 | 7.0 | **6.3** |
| Oct 2018 | 8.5 | **8.3** | 9.5 | 9.6 | 9.8 |
| Oct 2019 (COVID) | 31.0 | 31.2 | 31.1 | 32.0 | **29.9** |
| Oct 2020 (recovery) | **24.9** | 34.1 | 31.4 | 33.8 | 34.4 |
| Oct 2021 | **15.5** | 16.6 | 18.6 | 19.5 | 19.3 |
| Oct 2022 | **11.5** | 12.0 | 14.7 | 14.8 | 15.4 |
| Oct 2023 | 14.3 | 16.4 | 9.1 | 9.2 | **8.6** |
| Oct 2024 | 14.0 | 12.5 | **8.4** | 8.9 | 10.2 |
| *Oct 2025 (test)* | 10.5 | **8.8** | 12.6 | 13.5 | 12.1 |

### Why the time-series models did better in the test year

**The trees expected the market's fall to continue, but it levelled off.** Their forecasts for the test year were 10% to
12% too low, against 5% for ETS and 3% for SARIMA. The main cause is the market-growth features: with those set to zero
(no growth) for the test-year forecast, LightGBM's error drops from 12.6% to 8.0% and XGBoost's from 13.5% to 8.1%.

Four ideas help explain it:

1. **Concept drift.** The trees assume that the link between inputs and outcomes stays the same over time. Here it
   changed: October 2025 looked much like the two years before it, but the outcome was different.

   | Forecast made in | Market growth, last 12 months | Last 3 months | Next 12 months (actual) |
   |---|---|---|---|
   | Oct 2023 | −6% | +1% | −16% |
   | Oct 2024 | −16% | +5% | −10% |
   | Oct 2025 | −10% | +2% | **−1%** |

2. **Trees predict from similar past cases.** After earlier 12-month falls of 5% to 15%, the market was lower again a
   year later in 27 of 35 months (77%), so another fall was the typical outcome in the training data. The share depends
   on the range chosen, and those months overlap: they come from only a few downturns.
3. **Few independent examples of market change (pseudo-replication).** For the test year, the trees learned from about 916,000
   rows, but market growth has the same value for all 351 occupations in a month. That leaves only 223 different market
   readings, covering a handful of real rises and falls. A wrong market signal also pushes every occupation's forecast
   in the same direction, so the errors add up instead of cancelling out.
4. **Bias-variance trade-off.** ETS and SARIMA use only each occupation's own history and make stronger assumptions; the
   damped trend in ETS, for example, flattens out by design. They are harder to mislead but slower to follow a real
   change: in the 2023 and 2024 forecasts they were 9% to 15% too high, while LightGBM was within about 1%.

The effect of the market-growth features was tested directly (`diagnose.py`). Points 3 and 4 are theoretical explanations that fit the
results but were not tested separately. None of this explains why ETS did best in the October 2020 forecast: removing
the market-growth features barely changed LightGBM's error there.

### The forecast: November 2026 to October 2027

**ETS** is the main model, because the rule set in advance was the lowest cross-validation mean. **SARIMA**, the most
accurate model in the test year, is published next to it as a second opinion.

| | ETS | SARIMA |
|---|---|---|
| Total national job ads, compared with the previous 12 months | −7.7% | −4.4% |

- **Both models expect fewer job ads overall.** The size of the fall is uncertain: it is smaller than the models'
  typical forecast error.
- **They mostly agree on direction.** Of the 316 occupations averaging at least 20 ads a month, both models point the
  same way for 283 (84 up, 199 down).
- `tables/forecast_2027.csv` has both forecasts for every occupation and month. Its `gap_pct` column shows how far
  apart they are; a large gap marks an uncertain forecast.

## How to run

1. Install the packages in `requirements.txt` and download the data (see above).
2. Run the scripts in this order: `clean.py`, `forecast_ts.py` (about 3 minutes), `forecast_trees.py` (about 20 minutes),
   `evaluate.py`, `diagnose.py`.
3. The results are written to `tables/`:

   | File | Contents |
   |---|---|
   | `model_scores.csv` | mean, median and test error of each model |
   | `model_scores_by_fold.csv` | error of each model in each year |
   | `feature_ablation.csv` | LightGBM's error with and without each feature group |
   | `forecast_2027.csv` | the ETS and SARIMA forecasts for every occupation and month |
   | `diagnosis_*.csv` | the evidence for why the trees did worse in the test year |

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

The comparison tests which approach works better for this kind of data.

Large forecasting competitions disagree on this. In the M4 competition (100,000 mostly yearly, quarterly and monthly
series), statistical methods and combinations of them did well and pure machine-learning methods did poorly. In M5
(about 42,000 daily Walmart sales series), LightGBM-based global models clearly beat statistical methods. This data
sits between the two: like M4, it has few, smooth, monthly series; like M5, it has related series that move together
with the economy. In the results above, neither family wins clearly.

## Limitations

- **Few turning points to learn from.** Twenty years of data contain only a handful of large market swings, and no
  model predicted the COVID crash or the size of the recovery. Nine validation years and one test year are also too few
  to separate models whose scores are this close.
- **The test scores were not hidden.** They were visible while the feature groups were being chosen. The features and
  the main model were chosen on the cross-validation scores only, but SARIMA was picked as the second opinion because
  of its test score.
- **No tuning.** The tree ensembles use default settings, and SARIMA uses one fixed order for every occupation.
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

## References

- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61
  forecasting methods. *International Journal of Forecasting*, 36(1), 54–74.
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and
  conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.
