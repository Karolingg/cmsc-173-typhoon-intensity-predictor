# Implementation Plan

Condensed from *Typhoon Project Implementation Plan.pdf*. Presentation: 10 minutes plus 5 minutes Q&A.

## Scope

- **In scope:** 24 h RI label, three models plus a persistence baseline, time-based split, one rolling-origin check, rare-event metrics.
- **Out of scope (future work):** track forecasting, deep learning, satellite imagery, real-time operation, heavy hyperparameter tuning.

## Data flow

```
IBTrACS CSV -> 01_prep.py -> data/samples.csv -> 02_models.py  -> results/results.csv, results/results_fixed.csv, figs/pr_curve.png -> slides
                                             \-> 03_rolling.py -> results/rolling.csv, results/rolling_fixed.csv, figs/rolling.png -> slides
                                             \-> 04_errors.py  -> printed numbers -> docs/error_analysis.md
                                             \-> 05_intervals.py -> results/intervals.csv, results/rolling_intervals.csv
                                             \-> 06_operational.py -> results/operational_recall.csv
                                             \-> 07_calibration.py -> results/calibration.csv, figs/calibration.png
                                             \-> 08_environment.py -> data/samples_env.csv -> 09_env_models.py -> results/env_*.csv, figs/env_pr_curve.png
                                             \-> 10_realtime.py (+ JTWC a-decks) -> results/realtime.csv, results/realtime_intervals.csv
```

`common.py` is imported by `01_prep.py`, `02_models.py`, `03_rolling.py` and `04_errors.py`; `04_errors.py` also reuses the split and models from `02_models.py`; `01_prep.py` imports `FEATURES` from it.

## File contracts

| File | Reads | Writes | Key logic | Owner |
|---|---|---|---|---|
| `common.py` | none | none | FEATURES, TRAIN_END=2012, SEED=0, `load_samples()`, `recall_at_fpr()`, `threshold_at_fpr()` | Kyle |
| `01_prep.py` | IBTrACS WP CSV (downloads if missing) | `data/samples.csv` | main track, 6-hourly rows, per-storm shifts, exact 24 h gap, RI label | Kyle |
| `02_models.py` | `data/samples.csv` | `results/results.csv`, `figs/pr_curve.png` | time split, 3 models plus persistence and climatology, three metrics, PR plot | Karl |
| `03_rolling.py` | `data/samples.csv` | `results/rolling.csv`, `figs/rolling.png` | loop over cut years, boosting vs persistence and climatology, PR-AUC against base rate | Arnine |
| `04_errors.py` | `data/samples.csv` | none (prints) | missed RI cases at 10% FPR, false alarms, permutation importance | Karl |
| `05_intervals.py` | `data/samples.csv` | `results/intervals.csv`, `results/rolling_intervals.csv` | storm bootstrap of the fitted models; headline tables unchanged | Karl |
| `06_operational.py` | `data/samples.csv` | `results/operational_recall.csv` | 10% false-alarm threshold fixed on training folds, applied to the test seasons | Karl |
| `07_calibration.py` | `data/samples.csv` | `results/calibration.csv`, `figs/calibration.png` | reliability curve and Brier score; isotonic map fit on 2009-2012 | Karl |
| `08_environment.py` | `data/samples.csv`, OISST and NCEP/NCAR subsets | `data/samples_env.csv` | previous-day SST, 200-850 hPa shear, mid-level humidity, 500 km means; grids not committed | Karl |
| `10_realtime.py` | `data/samples.csv`, IBTrACS ATCF ids, TCGP a-decks 2021-2024 | `results/realtime.csv`, `results/realtime_intervals.csv` | headline models scored on real-time CARQ track features and on best tracks, same rows; a-decks not committed | Karl |
| `09_env_models.py` | `data/samples_env.csv` | `results/env_results.csv`, `results/env_onset.csv`, `results/env_rolling.csv`, `results/env_intervals.csv`, `results/env_operational.csv`, `figs/env_pr_curve.png` | track-only and track-plus-environment, both tuned on 2009-2012; does not rewrite `results.csv` | Karl |

## Steps

| Step | Task | Output | Est. time | Owner |
|---|---|---|---|---|
| 1 | Download data, check columns and row counts | Raw CSV loads | 30 min | Kyle |
| 2 | Clean, build 24 h label and features | `samples.csv` (about 41,600 rows) | 2 to 3 h | Kyle |
| 3 | Quick EDA in `01_prep.py`: RI rate by year and month, class balance | 2 sanity plots in `figs/` | 1 h | Kyle |
| 4 | Time split and baselines | Baseline scores | 1 h | Karl |
| 5 | Three-model comparison on the test period | `results.csv` | 2 h | Karl |
| 6 | Rolling-origin validation | `rolling.png` | 2 h | Arnine |
| 7 | Error analysis and caveats | Notes for the limits slide | 1 h | All |
| 8 | Slides and timed rehearsal | Deck, two run-throughs | 3 h | Arnine |

## Expected checks after prep

- About 41,600 samples from about 2,160 storms.
- RI rate near 7.5% overall (7.1% train, 9.8% test).
- The 24 h gap filter removes rows where a storm's record skips time.
- Features use only past shifts (1, 2, 4 rows); only the label looks ahead.

## Model settings

Headline settings are `TUNED_SETTINGS` in `02_models.py`, chosen on 2009–2012 validation PR-AUC and then refit through 2012. `FIXED_SETTINGS` are the comparison from before that search. `python 02_models.py --search` rewrites `results/tuning.csv` from seasons through 2012 and does not score 2013–2024. The normal run does not search again.

| Model | Fixed settings | Tuned settings | Role |
|---|---|---|---|
| Persistence | score = dw24, no fit | same | Baseline to beat |
| Logistic regression | StandardScaler + C=0.3, balanced weights | C=0.1 | Interpretable linear model |
| Random forest | 300 trees, min leaf 5, max_features sqrt, balanced | min leaf 10, max_features 1.0 | Non-linear, robust |
| Gradient boosting | HistGradientBoosting, 150 iter, lr 0.05, max leaf nodes 31, early stopping off | same (the search kept this row) | Strongest expected |

Reference run from the plan (ROC-AUC / PR-AUC): logistic 0.851 / 0.405, forest 0.868 / 0.460, boosting 0.877 / 0.465, persistence 0.819 / 0.321. Report whatever the final scripts produce, not these. The fixed-settings forest on the current test is 0.868 / 0.459 (`results/results_fixed.csv`).

The environmental comparison has its own settings in `CHOSEN` (`09_env_models.py`), chosen with the same grid and the same 2009–2012 rule on the rows that have SST, shear and humidity. `TUNED_SETTINGS` is not those winners. `python 09_env_models.py --search` does not score 2013–2024. The normal run does not search again.

## Rolling-origin check

Cut years 2000, 2004, 2008, 2012, 2016. Train on seasons up to the cut, test on the next 4 seasons. Plot PR-AUC per block next to the block's RI base rate.

## Pipeline rules

- Everything is per storm: all shifts use `groupby("SID")`.
- Features use the past only; only the label looks 24 h ahead.
- Split by season, never by shuffled rows.
- Model settings are chosen on 2009–2012, stored in `TUNED_SETTINGS`, and not tuned on the test seasons.
- FEATURES, TRAIN_END and SEED live only in `common.py`.
- Environmental fields are means at or before the sample time. They are not added to `FEATURES`.
- Only small files are committed; `data/` is regenerated with one command.

## Git workflow

- Branches: `prep` (Kyle), `models` (Karl), `rolling` (Arnine). Merge into `main` when the stage runs end to end.
- Agree on the `samples.csv` columns first; it is the only hand-off between stages.
- Before the final merge, run `python 01_prep.py && python 02_models.py && python 03_rolling.py && python 04_errors.py && python 05_intervals.py && python 06_operational.py && python 07_calibration.py` from a fresh clone. Run `05_intervals.py`, `06_operational.py` and `07_calibration.py` twice: the new files must match.

## Presentation (10 minutes)

| Time | Slide | Content |
|---|---|---|
| 1.5 min | Problem | What RI is, why it matters for the Philippines, 30 kt in 24 h |
| 1 min | Data and split | IBTrACS, 6-hour records, features, train through 2012, test 2013 onward |
| 1 min | Models | Three models and persistence; settings chosen on 2009–2012 |
| 3 min | Results | One table, one PR curve, base-rate line |
| 1.5 min | Rolling check | Performance per block, stability over time |
| 1 min | Limits and conclusion | Revised data, base-rate shift, 24 h scope |
| 1 min | Spare | Buffer |

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Data prep runs long | Use the 6-hourly, JTWC-wind-only version; skip extra columns |
| Models barely beat persistence | Report it honestly; lead with recall at fixed false-alarm rate |
| Download slow or blocked | Download once, share the CSV in the team drive |
| Rolling check runs out of time | Two blocks only (cut 2008 and 2012); rest is future work |
| Talk runs over 10 minutes | Move random forest to backup slides |

## Final checklist

- [ ] Scripts run top to bottom from the raw CSV.
- [ ] Results table has persistence, climatology, logistic regression, random forest and gradient boosting.
- [ ] PR curve and rolling plot have base rates labelled.
- [ ] Limits slide lists the three caveats.
- [ ] Two timed rehearsals under 10 minutes; everyone can explain every stage.
- [ ] Data citation: NOAA NCEI IBTrACS v04r01.
