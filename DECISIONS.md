# Decisions

Each entry records what was decided and why. Add new entries at the bottom.

## 1. RI label: wind rise of 30 kt or more in 24 h

Standard RI definition in the literature, and the one forecasters use.

## 2. JTWC wind (`USA_WIND`), main track, 6-hourly rows only

JTWC gives the most complete wind record for the West Pacific. Main-track 6-hourly rows give a regular time step, so row shifts map to fixed hours.

## 3. Exact 24 h gap for the label

A storm's record can skip times. Requiring the label row to be exactly 24 h ahead stops a 4-row shift from spanning a longer window.

## 4. Keep only wind below 100 kt

Storms near peak intensity can rarely gain another 30 kt, so those rows add easy negatives that inflate scores.

## 5. Features use the past only, computed per storm

All shifts use `groupby("SID")` so no row sees another storm, and only the label looks ahead.

## 6. Split by season: train through 2012, test 2013 onward

Rows from one storm are strongly related, so a shuffled split would leak. A season split also means every test storm is later than all training data.

## 7. Rolling-origin check over 4-season blocks

A single cut at 2012 could be lucky. Cuts at 2000, 2004, 2008, 2012 and 2016 test whether the ranking holds over time.

## 8. Persistence baseline (24 h wind change as score)

It is the one-line rule a forecaster would use, so the models must beat it to show value.

## 9. Fixed model settings, no tuning

Avoids tuning on the test seasons and keeps the comparison fair and reproducible.

## 10. Metrics: ROC-AUC, PR-AUC, recall at 10% false-alarm rate

The task is imbalanced (about 7.5% positive), so accuracy is misleading. PR-AUC is compared against the base rate, and recall at a fixed false-alarm rate is easy for a forecaster to read.

## 11. Scripts, not a notebook

Numbered scripts with one input and one output each let a teammate run or fix one stage without touching the others.

## 12. Raw and derived data are not committed

The IBTrACS CSV is about 115 MB and `01_prep.py` regenerates everything in `data/` with one command.

## 13. Gradient boosting trains without early stopping

scikit-learn turns early stopping on by default above 10,000 training rows, setting aside a random 10% of rows as a check set. In our runs it never stopped before 150 trees, so its only effect was discarding about 3,500 training rows, chosen row by row rather than by storm. `early_stopping=False` gives exactly the planned model (150 trees on all training seasons) and does not depend on a library default. Test scores moved both ways (PR-AUC 0.459 to 0.468, recall at 10% FPR 0.620 to 0.599), so this is not tuning. `03_rolling.py` must use the same setting (#14).

## 14. The error analysis is a script in the repo

The numbers in `docs/error_analysis.md` come from `04_errors.py`, so they can be rerun from a fresh clone like every other result and updated if the data changes (#17). It prints instead of writing files because its output is read once and summarised in the document. It reuses the split and models from `02_models.py`, so the analysis always matches the reported model.

## 15. No majority-class baseline row

A model that always predicts "no RI" scores ROC-AUC 0.5, PR-AUC equal to the base rate and zero recall by definition, so it adds no information. The no-skill floor is already shown by the `base_rate` column in `results/results.csv` and the dashed line in `figs/pr_curve.png`. Persistence is the baseline the models have to beat (#17).

## 16. The quick EDA lives in `01_prep.py`

The two sanity plots (RI rate by season and by month) describe the data `01_prep.py` has just built, so they are drawn there and saved to `figs/`. No extra script, and they regenerate in the fresh-clone run (#8, #17).

## 17. Non-tropical storm stages are kept

12% of samples (5,048 rows) are disturbance, extratropical, mixed, subtropical or unreported stages, with RI rates of 0-1.6% against 8.5% for tropical-stage rows. They are kept, as in the plan, because warnings are issued for these systems too and filtering them would move every result away from the plan's reference run. They are easy negatives that slightly flatter ROC-AUC; this is listed in the README caveats (#17).

## 18. Track points outside the West Pacific are kept

The IBTrACS West Pacific file holds the full track of every storm that was ever in the basin. About 1,500 samples (3.7%) take `USA_WIND` from a US agency other than JTWC West Pacific (mostly NHC East Pacific); 1,346 of them (3.2%) lie outside the West Pacific basin. They are kept, as in the plan: they belong to West Pacific storms, they are a small share, and removing them would mean rerunning every stage. Listed in the README caveats (#17).

## 19. The past-window gap fix is not applied

Only the label requires an exact 24 h gap. In 40 samples (0.1%, 10 storms, none of them RI) a hole in the record makes the past windows longer than their names, e.g. `dw24` covers 36-60 h. Dropping them changes nothing meaningful but would change every committed number, so they are kept and listed in the README caveats (#7, #17).

## 20. Seasons through 2024 only (`LAST_SEASON` in `01_prep.py`)

The newest season with finalized best tracks is 2024; later storms are still provisional. NOAA keeps updating IBTrACS: the file downloaded for the fresh-clone run already lists 2025 and 2026 rows (3,988 raw rows). Those rows do not survive the other filters today, so the output is unchanged (41,596 rows, 2,164 storms, seasons 1945-2024), but once NOAA finalizes 2025 a fresh download would add it to the test set and the committed tables would stop matching. `01_prep.py` keeps rows with `SEASON <= LAST_SEASON`, so the seasons end at 2024 by construction rather than by luck. Bump the constant when a new season is finalized, then rerun every stage (#27, #20).

## 21. Rolling-origin check covers 2021-2024 and reports recall at 10% FPR

The plan listed cuts 2000-2016 and compared models on ROC-AUC and PR-AUC only, which left the 2021-2024 seasons out of every rolling block and dropped the metric a forecaster reads most easily. Cut 2020 adds a sixth block, so the rolling check now covers every season in the main test period, and `recall_at_10fpr` uses the same `recall_at_fpr()` and `MAX_FPR` as `02_models.py`, so all three project metrics are reported in both stages. The model and settings are unchanged, so the first five blocks keep their ROC-AUC and PR-AUC values. Gradient boosting still beats persistence in every block on every metric (2021-2024: PR-AUC 0.414 vs 0.309, recall 0.556 vs 0.391, ROC-AUC 0.844 vs 0.796).

## 22. Uncertainty is a storm-level bootstrap, kept out of the headline tables

Rows from one storm are 6 h apart and their 24 h labels overlap, so they are not independent draws. A row-level bootstrap would treat the 6,077 test rows as the sample size and return intervals that are too narrow. The test set has 341 storms, and each rolling block has about 100 to 120. `05_intervals.py` fits the models once on the training seasons and resamples test storms with replacement, 1,000 times, with `SEED`. The 95% interval is the 2.5 and 97.5 percentiles. Paired differences share one draw: each model minus persistence, and random forest minus gradient boosting. The rolling check does the same for boosting minus persistence in each block. Output is `results/intervals.csv` and `results/rolling_intervals.csv`. `results.csv` and `rolling.csv` stay as they are, so the slides keep their numbers. Bounds are stored to 4 decimals because the forest-minus-boosting ROC-AUC upper bound is -0.0003, which rounds to 0.000 at 3 decimals.

On the 2013-2024 test, every gain over persistence excludes zero on ROC-AUC, PR-AUC and recall at 10% false alarms. Random forest minus gradient boosting excludes zero only for ROC-AUC (upper bound -0.0003); PR-AUC and recall include zero. Across rolling blocks, boosting's PR-AUC gain excludes zero in all six; ROC-AUC includes zero in 2001-2004 and recall includes zero in 2021-2024 (#36).

## 23. Comparison recall and operational recall are different numbers

`recall_at_10fpr` is the largest recall whose false-alarm rate on the test seasons is at most 10%. That ranks models at one false-alarm rate. A warning issued before the season starts cannot use that threshold. `06_operational.py` picks the same ROC point on out-of-fold scores from the training seasons: 5-fold `GroupKFold` by `SID`, so a storm never both fits the fold and sets the threshold. The fitted models are then trained on all seasons through 2012, and that fixed threshold is applied to 2013-2024. Persistence has nothing to fit. Its score is `dw24`, in 5 kt steps, so no cut lands on exactly 10%: 20 kt has a training false-alarm rate of 12.9% and 25 kt has 6.7%, so the threshold is 25 kt. On the test seasons the achieved false-alarm rates are 6.2%, 8.4%, 8.7% and 8.5%, and the recalls are 0.392, 0.529, 0.577 and 0.574 (persistence, logistic regression, random forest, gradient boosting). The comparison recalls stay 0.392, 0.569, 0.616 and 0.599. Both numbers are in `results/operational_recall.csv`. `results.csv` is unchanged, and `recall_at_10fpr` remains the comparison metric (#37).

## 24. Reliability is checked beside the ranking metrics, not instead of them

Logistic regression and random forest use `class_weight="balanced"`, which pushes scores above the true RI rate. Ranking metrics do not care, but a score of 0.7 is not a 70% chance. `07_calibration.py` draws a 10-bin reliability curve for the three models on the test seasons, in the same colours as `figs/pr_curve.png`, with the count on each bin of at least 20 test rows. Brier scores are 0.159 (logistic regression), 0.090 (random forest) and 0.069 (gradient boosting), against 0.088 for a constant prediction of the test RI rate. Only gradient boosting's raw scores are usable as probabilities, and only roughly.

Calibration uses seasons inside the training period: the model is fit through 2008 and an isotonic map is fit on 2009-2012. The model is not refit through 2012, because the map belongs to the scores it was shown. Isotonic creates ties, so ranking is not unchanged: on the holdout model PR-AUC falls by 0.029 to 0.045 and random-forest recall at 10% false alarms falls by 0.064. ROC-AUC falls by at most 0.008. Those calibrated scores are not the headline results. `results.csv` is unchanged (#38).

## 25. Climatology is a second baseline, unlike the majority-class row in entry 15

Entry 15 rejected a row that always scores "no RI": ROC-AUC 0.5, PR-AUC equal to the base rate, recall zero, so it adds nothing. Climatology does rank. Each test row is scored with the RI rate, in the training seasons, of its 5-degree latitude band, month and wind band (`<35`, `35-63`, `64-99` kt). The full cell's median size in the training seasons is about 50 rows, so a cell with fewer than 40 training rows falls back to latitude and wind, then to wind alone, then to the overall training rate. The cut is taken from those training cell sizes, not from the test scores. On 2013-2024, 5,814 of 6,077 rows keep the full cell, 251 fall back to latitude and wind, and 12 to wind alone. PR-AUC is 0.273, above the 0.098 base rate and below persistence at 0.321. ROC-AUC is 0.790 and recall at 10% false alarms is 0.386, both below persistence too. The fitted models beat both baselines. The same rule, using each block's own training seasons, is in the rolling check. The fifth series is violet `#7c3aed`, which stays clear of the blue, orange, green and gold on `figs/pr_curve.png`. The four existing rows of `results.csv` are unchanged (#39).

## 26. Onset is the first row of an RI episode

An episode is a run of RI rows with no non-RI sample of that storm between them, in `ISO_TIME` order. Positives are the first row of each episode. Negatives are rows outside an episode with `dw24` under 10 kt, the same cut the error analysis uses between "not started" and "already rising". Later rows of an episode, and non-RI rows that have already gained 10 kt, are excluded. The comparison scores the models already fit on the RI label. One extra gradient boosting model is trained on the onset label itself.

On the 2013-2024 test this subset has 3,590 rows and 166 onsets (base rate 4.6%). Persistence PR-AUC is 0.745, above gradient boosting at 0.512, because 119 of the 166 onsets have already gained 10 kt and therefore outrank every negative on `dw24`. Among the 47 onsets still under 10 kt (base rate 1.4%), persistence recall at a 10% false-alarm rate is 0 and PR-AUC is 0.021. Gradient boosting reaches recall 0.447 and PR-AUC 0.066. The model trained on the onset label reaches PR-AUC 0.104 and recall 0.404. `04_errors.py` prints both tables (#40).

## 27. Settings are chosen on 2009–2012, then the test seasons are scored once

Entry 9 fixed the settings by hand so the test seasons could not be used for tuning. That comparison stays in `FIXED_SETTINGS` and `results/results_fixed.csv`. The headline is now a small search, declared in `SEARCH` before it was run and scored on validation PR-AUC only. Fit is seasons through 2008. Validation is 2009–2012. No storm has more than one season, which the search checks, so a storm cannot sit in both windows and a `GroupKFold` would not change the split. On an exact tie the fixed setting wins, then the smaller model. The test seasons are not an argument of the search.

Winners, validation PR-AUC in parentheses, fixed setting second: logistic `C=0.1` (0.337 against 0.337), random forest `min_samples_leaf=10` and `max_features=1.0` (0.401 against 0.372), gradient boosting `learning_rate=0.05`, `max_iter=150`, `max_leaf_nodes=31` (0.428, and that row is the fixed setting). `max_features` is the float 1.0, every feature at a split. The winners are hardcoded in `TUNED_SETTINGS`. A normal run does not search again.

Refit on all seasons through 2012 and scored on 2013–2024 once. Logistic regression still rounds to 0.851 / 0.405 / 0.569. Random forest falls from 0.868 / 0.459 / 0.616 to 0.860 / 0.439 / 0.581. Gradient boosting stays 0.875 / 0.468 / 0.599, so `results/rolling.csv` is unchanged and `results/rolling_fixed.csv` matches it. The forest's validation gain did not hold on the test seasons. The settings were not changed after that was seen. Rolling blocks before 2013 use a boosting setting that the search scored on 2009–2012, including the 2009–2012 block itself. That setting is the one entry 9 already used, so those rolling numbers are the same ones published before the search. Entry 26 quotes the models from before this search. Gradient boosting did not change, so its onset numbers stay. The logistic and forest rows in `docs/error_analysis.md` are the tuned rerun. On the tuned models, every gain over persistence still excludes zero. Forest minus boosting excludes zero for ROC-AUC (-0.015, -0.0240 to -0.0064) and PR-AUC (-0.029, -0.0514 to -0.0027). The recall gap includes zero. Operational recall for the tuned forest is 0.539 at a test false-alarm rate of 0.085 (threshold 0.5965), against comparison recall 0.581. Logistic operational recall stays 0.529. Its raw Brier score is still 0.159. The tuned forest's raw Brier score is 0.104, worse than the 0.088 constant and worse than the fixed forest's 0.090 in entry 24. Isotonic still brings it to 0.069, and the holdout recall drop is 0.002 rather than 0.064. Persistence and gradient boosting operational and calibration numbers are unchanged (#41).

## 28. Environmental predictors are previous-day SST, deep shear and mid-level humidity

The track features stay the headline. SST, shear and humidity are a separate comparison, and they are not added to `FEATURES`, so `02_models.py` through `07_calibration.py` still reproduce `results/results.csv`. Ocean heat content is left out. The NESDIS daily satellite ocean-heat-content suite starts on 27 August 2012 (NCEI time coverage for that collection), after the 2009–2012 seasons used to choose settings, so it cannot be attached to the training rows the same way. A monthly climate ocean-heat field is not the ocean under the storm on that day.

SST is NOAA OISST v2.1 (Huang et al. 2021, *J. Climate*; the daily analysis begins 1 September 1981). The value is the previous calendar day, averaged inside 500 km of the centre, so the field is over before the sample and is not the storm's same-day cold wake. The 0.25° grid is read at 1° spacing (`horizStride=4`). A full-resolution daily archive for every season is too large for a fresh clone. Shear and humidity are NCEP/NCAR Reanalysis 1 (Kalnay et al. 1996, *Bull. Amer. Meteor. Soc.*) at the sample's own synoptic hour, which is the latest 6-hour analysis a warning at that hour could use. Shear is the magnitude of the area-mean 200 hPa wind minus the area-mean 850 hPa wind. Humidity is the mean of the area-mean 500 hPa and 700 hPa relative humidity. The West Pacific box is 58°N–2°S, 55°E–270°E. Both products are US government analyses, downloaded as subsets from NOAA PSL THREDDS into `data/env/`, which is git-ignored, along with `data/samples_env.csv`. `scipy` reads the NetCDF3 subsets and `certifi` supplies the certificates the system Python does not see. A later run reuses the files.

The first season is 1982, so a 1 January sample can see 31 December 1981. That drops the 14,946 rows from before 1982. Twelve later rows have no SST inside the radius (two in 1984, three in 1989, five in 1995, two in 1996) and are dropped. Shear and humidity matched every remaining row. The comparison has 26,638 rows: 20,561 in 1982–2012 (924 storms) and the same 6,077 test rows and 341 storms as the headline, because every 2013–2024 row is complete.

The #41 winners were chosen on the full 1945–2012 record and are not reused. Both feature sets are retuned on the complete rows with the same pre-declared grid: fit through 2008 (18,742 rows, 821 storms), validation 2009–2012 (1,819 rows, 103 storms), exact maximum validation PR-AUC, then the smaller model. No storm is in both windows. Winners, validation PR-AUC in parentheses: track logistic `C=1.0` (0.304), track forest min leaf 10 and `max_features="sqrt"` (0.385), track boosting learning rate 0.05, 100 iterations, 15 leaf nodes (0.413), environment logistic `C=3.0` (0.339), environment forest min leaf 20 and `max_features=0.5` (0.409), environment boosting the same 0.05 / 100 / 15 (0.475). `max_features=0.5` is a fraction of the columns. The integers stay integers. The winners are hardcoded in `CHOSEN`. A normal run does not search again, and the search does not score 2013–2024. The grid is `results/env_tuning.csv`.

Refit through 2012 and scored once. Track-only PR-AUC on this shorter record is 0.390 (logistic), 0.473 (forest) and 0.458 (boosting), against persistence 0.321. With the three fields those PR-AUCs are 0.437, 0.502 and 0.501. The storm bootstrap of environment minus track excludes zero for all three PR-AUC gains (0.047, 0.029, 0.043) and for the logistic and boosting ROC-AUC gains. The forest ROC-AUC interval includes zero (-0.0006 to 0.0165). Every recall interval includes zero. The settings were not changed after that was seen.

On the onset subset (3,590 rows, 166 onsets) persistence still leads the models trained on the RI label, at PR-AUC 0.745. Boosting rises from 0.596 to 0.614 and the forest from 0.565 to 0.596. Logistic regression falls from 0.610 to 0.536. The onset-trained booster stays at 0.823 against 0.822. Among the 47 onsets still under 10 kt, persistence still catches none, and boosting rises from PR-AUC 0.067 and recall 0.468 to 0.097 and 0.511.

The training-season threshold does not keep a 10% test false-alarm rate once the fields are added: 0.174 for logistic regression, 0.131 for the forest and 0.142 for boosting, against 0.097, 0.100 and 0.094 for the paired track-only models. The higher operational recall is that looser alarm. Mean SST is 28.12°C in the training seasons and 28.70°C on the test rows; mean shear falls from 8.59 m/s to 7.93 m/s and mean mid-level humidity rises from 63.02% to 66.27%. Brier score moves from 0.156 to 0.200 (logistic), 0.107 to 0.136 (forest) and 0.069 to 0.065 (boosting). Rolling blocks before 2013 use these settings, including the 2009–2012 block the settings were chosen on, and the training rows for those blocks start in 1982. Environmental boosting has the higher PR-AUC in all six blocks. Recall at a 10% false-alarm rate does not (#42).

## 29. The real-time check uses JTWC CARQ estimates for 2021–2024

Operational intensity and position come from the CARQ tau-0 lines of JTWC's a-decks in the NCAR Tropical Cyclone Guidance Project open archive. It is the only public archive found with JTWC's real-time estimates for the West Pacific. It has CARQ lines for every named storm from 2021 and none in 2020, so the check covers 2021–2024 rather than the full 2013–2024 test. Each lagged value is the estimate as issued at that earlier time, not as revised later, because that is what a forecaster had. `DIST2LAND` and `month` keep best-track values: no real-time land distance is archived, and month does not change. Labels stay best-track, because they are the outcome. A row is used only when estimates exist at 0, 6, 12 and 24 h before and the real-time wind is under 100 kt, matching the best-track cap. The models are not refit, so the gap measures input noise, not a different training set (#43).

## 30. The published comparison matches scores, not rows

No published West Pacific RI result uses these rows, inputs and case selection. The README compares on the two scores the literature reports: the false-alarm ratio and detection rate at a fixed threshold (added to `results/operational_recall.csv`, with the Peirce score), and the Brier skill score against climatology (added to `results/calibration.csv`, reference: the training RI rate on every test row). The training rate is the reference because it is what a forecaster could know in advance. Every quoted number names its source, and the text says where definitions differ (#44).
