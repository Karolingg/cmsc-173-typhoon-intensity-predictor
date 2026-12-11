# Evaluating Machine Learning Models for Predicting Rapid Intensification of West Pacific Tropical Cyclones from Best-Track Data

CMSC 173 project, UP Cebu.

## Problem

West Pacific tropical cyclones sometimes strengthen explosively: maximum sustained wind can rise by 30 kt or more within 24 hours, a change called rapid intensification (RI). RI is one of the hardest parts of storm forecasting and matters most for places like the Philippines, where a weak storm can reach typhoon strength before landfall. This project builds a 24-hour RI warning classifier from 6-hourly IBTrACS best-track records and asks whether logistic regression, random forest and gradient boosting can flag RI better than a persistence rule that simply extends the storm's recent 24 h wind trend. Models are trained on seasons through 2012 and tested on 2013 onward, with a rolling-origin check to see whether the ranking holds across time blocks.

## Folder layout

```
README.md          overview, how to run, design, results, caveats
PLAN.md            implementation plan: steps, file contracts, rules, risks
STATUS.md          current progress per stage
DECISIONS.md       design decisions and the reasons for them
requirements.txt   Python dependencies
.gitignore         keeps data CSVs and local clutter out of git
common.py          shared constants (FEATURES, TRAIN_END, SEED) and helpers
01_prep.py         raw IBTrACS CSV -> data/samples.csv
02_models.py       data/samples.csv -> results/results.csv, results/results_fixed.csv, figs/pr_curve.png
03_rolling.py      data/samples.csv -> results/rolling.csv, results/rolling_fixed.csv, figs/rolling.png
04_errors.py       data/samples.csv -> printed error analysis (docs/error_analysis.md)
05_intervals.py    data/samples.csv -> results/intervals.csv, results/rolling_intervals.csv
06_operational.py  data/samples.csv -> results/operational_recall.csv
07_calibration.py  data/samples.csv -> results/calibration.csv, figs/calibration.png
08_environment.py  data/samples.csv -> data/samples_env.csv (downloads grids into data/env/)
09_env_models.py   data/samples_env.csv -> results/env_results.csv and the other env tables, figs/env_pr_curve.png
10_realtime.py     data/samples.csv + JTWC a-decks -> results/realtime.csv, results/realtime_intervals.csv
11_case_study.py   data/samples.csv -> results/case_study.csv, figs/case_haiyan.png/.gif, figs/case_rai.png/.gif
data/              raw CSV, samples, environment grids and a-decks (git-ignored; regenerate with 01_prep.py, 08_environment.py and 10_realtime.py)
results/           small CSV tables for the slides (committed)
figs/              PNG figures for the slides (committed)
slides/            presentation deck (PDF export of the Canva deck)
docs/              supporting documents
```

## How to run

Requires Python 3.12 or newer, which the pinned package versions need.

Set up a virtual environment once, from the repo root:

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Activate it again in every new terminal, then run the stages in order:

```
python 01_prep.py
python 02_models.py
python 03_rolling.py
python 04_errors.py
python 05_intervals.py
python 06_operational.py
python 07_calibration.py
python 08_environment.py
python 09_env_models.py
python 10_realtime.py
python 11_case_study.py
```

`01_prep.py` downloads the IBTrACS file (about 115 MB) into `data/` on first run. It keeps seasons through 2024: `LAST_SEASON` pins the newest finalized season, so a later NOAA download cannot change `data/samples.csv` and the committed tables still match. `02_models.py` and `03_rolling.py` also write `results/results_fixed.csv` and `results/rolling_fixed.csv`, the same splits with the settings from before the 2009–2012 search. `python 02_models.py --search` rewrites `results/tuning.csv` from seasons through 2012 and does not score 2013–2024. The normal run uses the winners already stored in `TUNED_SETTINGS` and does not search again. `04_errors.py` writes no files; it prints the numbers in `docs/error_analysis.md`. `05_intervals.py` refits the same models and only resamples the test storms; a second run writes the same interval files. `06_operational.py` writes the recall at a threshold fixed on the training seasons; a second run matches the first. `07_calibration.py` writes the reliability figure; a second run matches the first. `08_environment.py` downloads West Pacific subsets of daily OISST and 6-hourly NCEP/NCAR Reanalysis (302 files) into `data/env/` on first run and reuses them. It writes `data/samples_env.csv`. The grids and that CSV are git-ignored. `09_env_models.py` writes the environmental comparison (`results/env_results.csv`, `results/env_onset.csv`, `results/env_rolling.csv`, `results/env_intervals.csv`, `results/env_operational.csv`, `figs/env_pr_curve.png`). `python 09_env_models.py --search` rewrites `results/env_tuning.csv` from seasons through 2012 and does not score 2013–2024. The normal run uses the winners stored in `CHOSEN` and does not search again. A second run writes the same files. Neither script changes `results/results.csv`. The download needs `scipy` and `certifi`, both pinned in `requirements.txt`. `10_realtime.py` downloads the 2021-2024 West Pacific a-decks (about 100 small text files) into `data/adecks/` on first run and reuses them; a second run writes the same files.

## Design

| Item | Choice |
|---|---|
| Data | NOAA IBTrACS v04r01 West Pacific, main track, 6-hourly rows, JTWC wind (`USA_WIND`), seasons through 2024 (`LAST_SEASON` in `01_prep.py`) |
| Label | RI = 1 if wind rises by 30 kt or more over the next 24 h (exact 24 h gap, current wind below 100 kt) |
| Features | LAT, LON, USA_WIND, DIST2LAND, wind change over 6/12/24 h, position change over 6 h, month |
| Split | Train on seasons through 2012, test on 2013 onward; rolling-origin check over 4-season blocks |
| Models | Logistic regression, random forest, gradient boosting; persistence baseline (24 h wind change as score); climatology baseline (training RI rate by latitude, month and wind band) |
| Metrics | ROC-AUC, PR-AUC (base rate is the floor), recall at a 10% false-alarm rate |

`08_environment.py` adds SST, shear and humidity for seasons from 1982. Those columns are not in `FEATURES`. The results table below stays the track-only headline.

## Results

### Model comparison (`02_models.py`)

Trained on seasons 1945–2012 (35,519 rows, 1,823 storms), tested on 2013–2024 (6,077 rows, 341 storms). The test RI rate is 9.8%, which is the PR-AUC of a model with no skill. Settings were chosen on 2009–2012 (fit through 2008, scored by validation PR-AUC) and the winners were refit on every season through 2012. The table below is that one test pass. `results/results_fixed.csv` is the same split with the settings from before the search.

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Persistence (24 h wind change) | 0.819 | 0.321 | 0.392 |
| Logistic regression | 0.851 | 0.405 | 0.569 |
| Random forest | 0.860 | 0.439 | 0.581 |
| Gradient boosting | 0.875 | 0.468 | 0.599 |
| Climatology (latitude, month, wind) | 0.790 | 0.273 | 0.386 |

Fixed settings, same test seasons:

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Persistence (24 h wind change) | 0.819 | 0.321 | 0.392 |
| Logistic regression (C=0.3) | 0.851 | 0.405 | 0.569 |
| Random forest (min leaf 5, sqrt features) | 0.868 | 0.459 | 0.616 |
| Gradient boosting | 0.875 | 0.468 | 0.599 |
| Climatology (latitude, month, wind) | 0.790 | 0.273 | 0.386 |

![Precision-recall curves on the test seasons](figs/pr_curve.png)

- All three tuned models beat persistence on every metric. At the same 10% false-alarm rate they catch 57–60% of RI cases, against 39% for persistence.
- The search is the grid in `SEARCH` (`02_models.py`), written down before it ran, with every validation score in `results/tuning.csv`. Logistic `C` moved from 0.3 to 0.1 (validation PR-AUC 0.337 either way) and the test scores still round to 0.851 / 0.405 / 0.569. The forest moved from min leaf 5 and `max_features="sqrt"` to min leaf 10 and `max_features=1.0`: validation PR-AUC rose from 0.372 to 0.401, and test PR-AUC fell from 0.459 to 0.439. Gradient boosting's winner is the pre-search row (learning rate 0.05, 150 iterations, 31 leaf nodes), so its scores are unchanged. The settings were not edited after the test scores were seen.
- Climatology scores each row with the training RI rate of its 5-degree latitude band, month and wind band (`<35`, `35-63`, `64-99` kt). A cell with fewer than 40 training rows falls back to latitude and wind, then wind alone. It has real ranking skill (PR-AUC 0.273 against the 0.098 base rate) but does not beat persistence (0.321). 5,814 of 6,077 test rows use the full cell. This is not the majority-class row rejected in `DECISIONS.md` entry 15: that score never ranks, and this one does.
- Gradient boosting leads the tuned forest on ROC-AUC and PR-AUC, and those two gaps exclude zero in the storm bootstrap below. Recall at a 10% false-alarm rate is 0.599 against 0.581, and that gap includes zero. The two models still give the same warning on 95.4% of test rows. The fixed-settings forest was the near-tie from before the search (PR-AUC 0.459 against 0.468, recall 0.616 against 0.599).
- Gradient boosting mostly recognises RI that is already underway: recall is 79% when a storm has gained 20 kt or more in the past 24 h, but 9–12% when it has not started intensifying. Details in [`docs/error_analysis.md`](docs/error_analysis.md).

`recall_at_10fpr` is the comparison metric: its threshold is chosen on the test seasons, so the models are ranked at the same 10% false-alarm rate. The operational estimate fixes the threshold first, on 5-fold out-of-fold scores within the training seasons (grouped by storm), and then applies that threshold to 2013-2024. The test false-alarm rate is not 10%. Persistence has no fit; its score is `dw24`, which moves in 5 kt steps, so 25 kt is the cut that stays at or under 10% on the training seasons (6.7%; 20 kt is already 12.9%).

| Model | Threshold | Operational recall | Operational false-alarm rate | Comparison recall |
|---|---|---|---|---|
| Persistence (24 h wind change) | 25 kt | 0.392 | 0.062 | 0.392 |
| Logistic regression | 0.6891 | 0.529 | 0.084 | 0.569 |
| Random forest | 0.5965 | 0.539 | 0.085 | 0.581 |
| Gradient boosting | 0.1617 | 0.574 | 0.085 | 0.599 |

`results/operational_recall.csv` also has the false-alarm ratio at that threshold (false alarms over all warnings) and the Peirce skill score (recall minus false-alarm rate), the scores published RI guidance reports. Gradient boosting: false-alarm ratio 0.578, Peirce 0.489. Persistence: 0.593 and 0.330.

### Calibration (`07_calibration.py`)

Raw scores are not all usable as probabilities. Logistic regression and random forest use balanced class weights, so a high score is not the chance of RI: both curves sit below the diagonal in `figs/calibration.png`. Brier scores on the test seasons are 0.159 and 0.104. Predicting the test RI rate for every row scores 0.088, so both are worse than that constant. Gradient boosting is not reweighted. Its curve follows the diagonal and its Brier score is 0.069.

An isotonic map, fit on 2009-2012 scores from a model fit through 2008, brings all three Brier scores to 0.069-0.072. The base model is not refit through 2012, because that would change the scores the map was built for, and the headline metrics are left as they are. On this holdout model the map does change ranking: isotonic ties many scores and PR-AUC falls by 0.034-0.046. Random-forest recall at a 10% false-alarm rate falls by 0.002. ROC-AUC falls by less than 0.01. The chart draws bins with at least 20 test rows; every bin's count is in `results/calibration_bins.csv`.

![Reliability of raw and isotonic scores on the test seasons](figs/calibration.png)

The resampling is by storm, not by row: rows of one storm are 6 hours apart and their 24 h label windows overlap, so the effective sample is the 341 test storms rather than the 6,077 rows. `05_intervals.py` fits each model once and redraws test storms with replacement 1,000 times (`SEED`). The 95% intervals are percentiles of that distribution. Paired gaps share a draw. Bounds in the files keep 4 decimals, so a bound that rounds to 0.000 at 3 decimals still shows its sign.

| Comparison | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Logistic regression - persistence | 0.032 (0.0173 to 0.0475) | 0.084 (0.0583 to 0.1105) | 0.177 (0.1188 to 0.2280) |
| Random forest - persistence | 0.041 (0.0203 to 0.0623) | 0.118 (0.0733 to 0.1700) | 0.189 (0.1298 to 0.2553) |
| Gradient boosting - persistence | 0.055 (0.0372 to 0.0765) | 0.147 (0.1034 to 0.1957) | 0.207 (0.1491 to 0.2721) |
| Random forest - gradient boosting | -0.015 (-0.0240 to -0.0064) | -0.029 (-0.0514 to -0.0027) | -0.019 (-0.0524 to 0.0171) |

Every model's gain over persistence excludes zero on all three metrics. Random forest minus gradient boosting excludes zero for ROC-AUC and PR-AUC, with boosting ahead. The recall interval includes zero. Each model's own interval, and the storm counts, are in `results/intervals.csv`.

### Rolling-origin check (`03_rolling.py`)

Gradient boosting (same settings as above) against persistence, trained on every season up to each cut and tested on the next 4 seasons. The base rate is each block's RI rate, the PR-AUC of a model with no skill. The search kept those boosting settings, so `results/rolling_fixed.csv` matches this table.

| Test seasons | Test rows | Test storms | Base rate | Boosting PR-AUC | Persistence PR-AUC | Climatology PR-AUC | Boosting recall at 10% FPR | Persistence recall at 10% FPR | Boosting ROC-AUC | Persistence ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 2001–2004 | 2,347 | 122 | 9.2% | 0.280 | 0.216 | 0.196 | 0.428 | 0.312 | 0.809 | 0.778 |
| 2005–2008 | 1,730 | 105 | 12.3% | 0.463 | 0.372 | 0.266 | 0.596 | 0.404 | 0.871 | 0.807 |
| 2009–2012 | 1,819 | 103 | 7.7% | 0.428 | 0.232 | 0.295 | 0.643 | 0.357 | 0.854 | 0.798 |
| 2013–2016 | 2,054 | 118 | 11.6% | 0.526 | 0.413 | 0.312 | 0.643 | 0.433 | 0.887 | 0.828 |
| 2017–2020 | 2,204 | 122 | 8.5% | 0.450 | 0.248 | 0.234 | 0.615 | 0.342 | 0.893 | 0.829 |
| 2021–2024 | 1,819 | 101 | 9.3% | 0.414 | 0.309 | 0.302 | 0.556 | 0.391 | 0.844 | 0.796 |

![PR-AUC per 4-season test block](figs/rolling.png)

- Gradient boosting beats persistence and climatology in all six blocks on PR-AUC, so the ranking from the 2012 split is not an accident of one cut. At a 10% false-alarm rate it catches 43–64% of RI cases per block, against 31–43% for persistence. Climatology beats persistence on PR-AUC only in 2009–2012 (0.295 against 0.232).
- PR-AUC rises and falls with the block's RI rate, most clearly for persistence, so scores should be read against each block's own base rate rather than compared across blocks. ROC-AUC, which does not depend on the base rate, stays between 0.81 and 0.89 for boosting.
- Boosting's lead is largest in the low-RI blocks (2009–2012 and 2017–2020, about +0.2 PR-AUC). The 2013–2016 block scores higher than the full 2013–2024 test above because it covers only 4 of those 12 seasons, and they had more RI.
- The same storm bootstrap, for boosting minus persistence in each block, is in `results/rolling_intervals.csv`, with train and test row and storm counts on every row. The PR-AUC gain excludes zero in all six blocks. ROC-AUC includes zero in 2001–2004 (-0.0092 to 0.0685), and recall includes zero in 2021–2024 (-0.0455 to 0.2700). Every other block gap excludes zero.

### Environmental predictors (`08_environment.py`, `09_env_models.py`)

The headline table above is unchanged. It uses the track features only, fit on 1945–2012. This section is a separate comparison. Three fields are attached to each sample from 1982 onward, the first season whose previous day still falls inside the daily OISST record (the analysis starts on 1 September 1981):

- Sea surface temperature: NOAA OISST v2.1, the previous calendar day, so the field is finished before the sample and is not the storm's same-day cold wake. The 0.25° grid is read at 1° spacing.
- Vertical wind shear: NCEP/NCAR Reanalysis 1, the vector difference of the 200 hPa and 850 hPa winds at the sample's own synoptic hour (00, 06, 12 or 18 UTC). The shear is the magnitude of the area-mean wind difference, not the mean of the pointwise shear.
- Mid-level relative humidity: the mean of the 500 hPa and 700 hPa relative humidity from the same analysis and hour.

Each value is the mean of the cell centres inside 500 km of the storm. Ocean heat content is not included. The NESDIS daily satellite ocean-heat-content suite begins on 27 August 2012, which is after the seasons used to choose settings. Sources and the reason are in `DECISIONS.md` entry 28.

`data/samples_env.csv` has the 26,650 rows from 1982–2024. Twelve of them have no SST (two in 1984, three in 1989, five in 1995, two in 1996) and are dropped. The 14,946 rows from before 1982 are not in this file. The comparison uses the remaining 26,638 rows. Training is 1982–2012 (20,561 rows, 924 storms). The test is the same 6,077 rows and 341 storms as the headline table, because every 2013–2024 row has all three fields. The new columns are not in `FEATURES`, so `02_models.py` through `07_calibration.py` still reproduce the headline.

Both feature sets were retuned on these rows with the grid and the rule from the headline search: fit through 2008 (18,742 rows, 821 storms), choose on 2009–2012 validation PR-AUC (1,819 rows, 103 storms), then refit through 2012 and score 2013–2024 once. The winners are not the headline settings. Track only: logistic `C=1.0`, forest min leaf 10 and `max_features="sqrt"`, boosting learning rate 0.05, 100 iterations and 15 leaf nodes. With the environmental fields: logistic `C=3.0`, forest min leaf 20 and `max_features=0.5`, and the same boosting settings. Validation PR-AUC for boosting was 0.475 against 0.413. The full grid is `results/env_tuning.csv`. The settings were not edited after the test scores were seen.

Track only, on this shorter record:

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Persistence (24 h wind change) | 0.819 | 0.321 | 0.392 |
| Logistic regression (C=1.0) | 0.850 | 0.390 | 0.561 |
| Random forest (min leaf 10, sqrt features) | 0.869 | 0.473 | 0.628 |
| Gradient boosting (lr 0.05, 100 iter, 15 leaves) | 0.870 | 0.458 | 0.606 |
| Climatology (latitude, month, wind) | 0.784 | 0.269 | 0.338 |

Track plus SST, shear and humidity. Persistence and climatology do not use the new fields, so they are not repeated.

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Logistic regression (C=3.0) | 0.866 | 0.437 | 0.582 |
| Random forest (min leaf 20, max_features 0.5) | 0.878 | 0.502 | 0.633 |
| Gradient boosting (same settings as the track row) | 0.885 | 0.501 | 0.631 |

![Precision-recall curves with and without the environmental predictors](figs/env_pr_curve.png)

- Persistence matches the headline row because the test rows are the same and persistence does not train. Climatology is lower than its headline row (0.269 against 0.273) because its rates come from 1982–2012: 5,565 of 6,077 test rows keep the full cell, 498 fall back to latitude and wind, and 14 to wind alone.
- The track-only forest here (PR-AUC 0.473) is above the headline forest (0.439). This search kept `max_features="sqrt"`, and the fit starts in 1982. That is a different model from the headline, not a revision of it.
- Adding the three fields raises PR-AUC by 0.047 (logistic regression), 0.029 (random forest) and 0.043 (gradient boosting). The same storm bootstrap as `05_intervals.py`, environment minus track, excludes zero for all three PR-AUC gains and for the logistic and boosting ROC-AUC gains. The forest's ROC-AUC interval includes zero. Every recall interval includes zero.

| Comparison (environment minus track) | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Logistic regression | 0.016 (0.0065 to 0.0254) | 0.047 (0.0237 to 0.0701) | 0.022 (-0.0210 to 0.0597) |
| Random forest | 0.008 (-0.0006 to 0.0165) | 0.029 (0.0035 to 0.0534) | 0.005 (-0.0246 to 0.0340) |
| Gradient boosting | 0.015 (0.0070 to 0.0232) | 0.043 (0.0190 to 0.0690) | 0.025 (-0.0099 to 0.0494) |

Onset is the same test subset as the caveat below: 3,590 rows, 166 onsets, base rate 4.6%. Persistence stays at PR-AUC 0.745 and recall 0.717, and it still leads every model trained on the RI label. The environmental fields raise boosting PR-AUC from 0.596 to 0.614 and the forest from 0.565 to 0.596. Logistic regression's onset PR-AUC falls from 0.610 to 0.536, while its ROC-AUC rises from 0.886 to 0.904. The booster trained on the onset label itself stays level (0.823 against 0.822).

Among the 47 onsets whose past 24 h wind change is still under 10 kt (base rate 1.4%), persistence still catches none (PR-AUC 0.021). Boosting rises from PR-AUC 0.067 and recall 0.468 to 0.097 and 0.511. The forest rises from 0.057 and 0.447 to 0.096 and 0.489. Logistic regression rises from 0.032 and 0.298 to 0.041 and 0.383. The onset-trained booster rises from 0.088 and 0.468 to 0.103 and 0.511. The track-only quiet-slice numbers are close to the headline booster's 0.066 and 0.447, and they are not the same fit.

The operational threshold, fixed on training-season out-of-fold scores, holds near a 10% test false-alarm rate for the track-only models and does not hold once the environmental fields are added. The higher operational recall in that column is a looser alarm, not a gain at the same false-alarm rate. The comparison recall is the column that forces 10%. Mean SST on the complete rows is 28.12°C in the training seasons and 28.70°C on the test rows. Mean shear falls from 8.59 m/s to 7.93 m/s, and mean mid-level humidity rises from 63.02% to 66.27%. Brier score improves only for boosting (0.069 to 0.065). Logistic regression goes from 0.156 to 0.200 and the forest from 0.107 to 0.136, both still worse than the 0.088 constant.

| Feature set | Model | Threshold | Operational recall | Operational false-alarm rate | Comparison recall | Brier |
|---|---|---|---|---|---|---|
| Track | Persistence | 25 kt | 0.392 | 0.062 | 0.392 | |
| Track | Logistic regression | 0.6946 | 0.551 | 0.097 | 0.561 | 0.156 |
| Track | Random forest | 0.5687 | 0.630 | 0.100 | 0.628 | 0.107 |
| Track | Gradient boosting | 0.1478 | 0.589 | 0.094 | 0.606 | 0.069 |
| Track plus environment | Logistic regression | 0.6924 | 0.727 | 0.174 | 0.582 | 0.200 |
| Track plus environment | Random forest | 0.5958 | 0.692 | 0.131 | 0.633 | 0.136 |
| Track plus environment | Gradient boosting | 0.1389 | 0.707 | 0.142 | 0.631 | 0.065 |

Rolling-origin check, same cuts as `03_rolling.py`, boosting only. Training rows start in 1982 rather than 1945. Blocks before 2013, including 2009–2012, use settings chosen on 2009–2012. Environmental boosting has the higher PR-AUC in every block. ROC-AUC is higher in five blocks and lower in 2001–2004 (0.807 against 0.812). Recall at a 10% false-alarm rate is higher in 2005–2008 and 2013–2016, tied in 2009–2012 (0.636), and lower in the other three. Persistence matches the headline rolling rows.

| Test seasons | Base rate | Track boosting PR-AUC | Environmental boosting PR-AUC | Persistence PR-AUC |
|---|---|---|---|---|
| 2001–2004 | 9.2% | 0.284 | 0.312 | 0.216 |
| 2005–2008 | 12.3% | 0.474 | 0.551 | 0.372 |
| 2009–2012 | 7.7% | 0.413 | 0.475 | 0.232 |
| 2013–2016 | 11.6% | 0.516 | 0.542 | 0.413 |
| 2017–2020 | 8.5% | 0.444 | 0.498 | 0.248 |
| 2021–2024 | 9.3% | 0.413 | 0.463 | 0.309 |

The other columns are in `results/env_rolling.csv`. Intervals are in `results/env_intervals.csv`. Onset rows are in `results/env_onset.csv`.

### Real-time track estimates (`10_realtime.py`)

Best tracks are reanalysed after each season. At warning time a forecaster has JTWC's operational estimate instead: the CARQ tau-0 lines of JTWC's a-decks, archived by the NCAR Tropical Cyclone Guidance Project. That archive has CARQ lines for every named West Pacific storm from 2021 on and none in 2020, so this check covers the 2021–2024 test seasons.

For each test row the track features (`LAT`, `LON`, `USA_WIND`, `dw6`, `dw12`, `dw24`, `dlat6`, `dlon6`) are rebuilt from the estimates issued at that time and 6, 12 and 24 h earlier, each as it was issued then. `DIST2LAND` and `month` keep their best-track values. The label stays the best-track outcome, because that is what happened. The models are the headline fit (seasons through 2012, best tracks), and the same rows are scored both ways.

1,177 of the 1,819 test rows in 2021–2024 have all four estimates (88 of 101 storms, 123 RI cases). The rest are mostly early rows of a storm, before JTWC's real-time track reaches 24 h back, so the subset leans toward later, stronger stages. Real-time and best-track wind differ on 51% of these rows (mean absolute gap 3.3 kt), and `dw24` differs on 63%.

| Model | Best track: ROC-AUC | PR-AUC | Recall at 10% FPR | Real time: ROC-AUC | PR-AUC | Recall at 10% FPR |
|---|---|---|---|---|---|---|
| Persistence (24 h wind change) | 0.793 | 0.328 | 0.439 | 0.798 | 0.295 | 0.325 |
| Logistic regression | 0.825 | 0.383 | 0.528 | 0.845 | 0.433 | 0.537 |
| Random forest | 0.840 | 0.425 | 0.577 | 0.825 | 0.414 | 0.545 |
| Gradient boosting | 0.851 | 0.455 | 0.569 | 0.852 | 0.442 | 0.561 |
| Climatology (latitude, month, wind) | 0.778 | 0.331 | 0.366 | 0.775 | 0.326 | 0.366 |

- Gradient boosting loses 0.013 PR-AUC and 0.008 recall on real-time inputs. The forest loses 0.011 and 0.032. Logistic regression gains. None of these gaps exclude zero in the storm bootstrap (`results/realtime_intervals.csv`); with 88 storms the intervals are wide (boosting PR-AUC -0.079 to 0.057).
- Persistence loses the most recall (0.439 to 0.325, interval -0.277 to 0.036): its only input is the 24 h wind change, which is the feature real-time estimates revise most.
- The three trained models still beat persistence on real-time inputs, by 0.21–0.24 recall at a 10% false-alarm rate.
- By best-track wind band, boosting PR-AUC is 0.399 against 0.339 at 35–63 kt and 0.569 against 0.589 at 64–99 kt. Below 35 kt there are only 2 RI cases. All bands are in `results/realtime.csv`.

So, on this subset, the headline is not an artefact of best-track cleaning, but the check is small (4 seasons, 88 storms) and leaves out each storm's first day.

### Two Philippine landfalls (`11_case_study.py`)

Two test-season storms, scored every 6 hours by the headline gradient boosting fit. A warning is a score at or above 0.144, the 10% false-alarm point on the whole 2013–2024 test set, so these warnings are the same ones behind the 0.599 recall. Times at 100 kt or more are outside the samples (DECISIONS.md 4) and show as gaps. Each storm also has a GIF that reveals the same figure 6 hours at a time.

| Storm | Rows | RI rows | RI rows warned | False alarms | First RI row warned |
|---|---|---|---|---|---|
| Haiyan (Yolanda), 2013 | 13 | 7 | 5 | 0 | No |
| Rai (Odette), 2021 | 22 | 8 | 1 | 1 | No |

- Haiyan: the first two RI rows, at 35–40 kt with `dw24` of 15 kt, score 0.09 and 0.14. From 12:00 UTC on 4 November, at 45 kt, every RI row is warned, with scores up to 0.55.
- Rai: from 14 to 15 December it gained 20–25 kt a day with scores of 0.10–0.13, just under the threshold, and only the last RI row before 100 kt, with `dw24` at 30 kt, is warned. Its second RI spell, on 17 December after crossing the Philippines, has a 24 h loss of 20–50 kt and two of its three rows are within 40 km of land, so the score stays under 0.05.

Both storms show the limit in `docs/error_analysis.md`: the model confirms RI that is already under way and misses its onset, and it has nothing to go on when a storm re-intensifies after weakening over land. The per-row scores are in `results/case_study.csv`.

### How this compares with published RI guidance

Published West Pacific RI guidance reports different scores on different cases, so the comparison below matches the score where it can and says where the cases differ.

- **Detection and false alarms.** Knaff, Sampson and Strahl (2020) summarise the Atlantic and East Pacific statistical RI guidance for a 30 kt rise in 24 h as detecting 35–60% of RI cases with false-alarm ratios of 60–65% (Kaplan et al. 2015). At the threshold fixed on the training seasons, gradient boosting here detects 57.4% with a false-alarm ratio of 57.8% (`results/operational_recall.csv`). Those guidance numbers are for other basins, run on real-time inputs, so this is a sense of scale, not a like-for-like result.
- **Brier skill against climatology.** RIPA, JTWC's operational RI aid built for the West Pacific (Knaff et al. 2018; Knaff, Sampson and Strahl 2020), reports dependent-sample Brier skill scores of about 10% to nearly 30% against climatological frequency for its RI thresholds, developed without storms that made landfall in the forecast period; its independent 2018–2019 skill, with and without landfalling cases, is shown only in figures. Against the training RI rate (7.1%), gradient boosting here has a Brier skill score of 0.228; isotonic-calibrated logistic regression and random forest have 0.193 and 0.224 (`results/calibration.csv`). The uncalibrated logistic regression and random forest are below zero because of their class weights.
- **What differs.** RIPA and SHIPS-RII use environmental, satellite and ocean-heat predictors and real-time inputs, and were developed without landfalling cases. This project uses track history on best tracks (real-time only in the 2021–2024 check above) and keeps landfalling cases. No published number found uses the same rows, so none of these is a head-to-head ranking.

## Caveats

- Best-track winds are revised after each storm, so the data is cleaner than what a forecaster sees in real time. On JTWC's real-time estimates for 2021–2024, boosting's PR-AUC moved from 0.455 to 0.442 and the gap's interval includes zero; that check covers 88 storms and leaves out each storm's first day (`10_realtime.py`).
- The RI rate differs between the training and test seasons (7.1% against 9.8%), which shifts the PR-AUC floor.
- Settings were chosen on 2009–2012. That block is also a rolling test block, and earlier rolling blocks are scored with a setting selected from later seasons. Gradient boosting's selected setting is the one already in use before the search, so the rolling numbers did not move. The forest's test scores are worse than its fixed-settings scores; the validation gain did not hold, and the settings were left as chosen.
- SST, shear and humidity are analyses, not the fields a forecaster had in real time, and they cover 1982 onward at 1° (SST) and 2.5° (the reanalysis). Ocean heat content is not included. On the paired comparison, PR-AUC rises and the recall gain at a 10% false-alarm rate does not clear zero. A threshold fixed on the training seasons no longer holds that false-alarm rate once the fields are added. Details are in the environmental section above.
- The task is a 24-hour warning, not a long-range forecast. Within those 24 hours, gradient boosting mostly recognises RI that is already underway: recall is 79% after a gain of 20 kt or more in the past 24 h but 9-12% before intensification starts, and only 33% of RI storms are warned at their first RI time step. On an onset-only subset (the first row of each RI episode, against quiet rows whose past 24 h change is under 10 kt), 119 of 166 test onsets have already gained 10 kt. Persistence then has PR-AUC 0.745, because those rows outrank every negative. Among the 47 onsets still under 10 kt, persistence catches none at a 10% false-alarm rate and gradient boosting catches 45% (PR-AUC 0.066, against a 1.4% base rate) ([`docs/error_analysis.md`](docs/error_analysis.md)).
- Samples include non-tropical storm stages (12% of rows, RI rate 0-1.6%). They are easy negatives that make ROC-AUC look slightly better.
- About 3.7% of samples take their wind from a US agency other than JTWC West Pacific, mostly points where the storm was outside the West Pacific basin (3.2% of samples).
- In 40 samples (0.1%, none of them RI) a gap in the record makes the past wind changes cover a longer window than their names, e.g. `dw24` spans 36-60 h.

Decisions behind the last three points: `DECISIONS.md` entries 17-19.

## Team and deliverables

| Member | Owns | Branch | Hands off | To | Used for |
|---|---|---|---|---|---|
| Kyle | `common.py`, `01_prep.py`, RI label, split year (`TRAIN_END`), final integration | `prep` | `data/samples.csv` (about 41,600 rows), `common.py` helpers, fresh-clone run on `main` | Karl, Arnine | Input to `02_models.py` and `03_rolling.py` |
| Karl | `02_models.py`, `04_errors.py`, results table, PR curve, error analysis | `models` | `results/results.csv` (5 rows), `figs/pr_curve.png` | Arnine | Results slide |
| Arnine | `03_rolling.py`, slides | `rolling` | `results/rolling.csv` (18 rows), `figs/rolling.png`, Canva deck (PDF in `slides/`) | Whole team | Rolling-check slide, presentation |

### What each hand-off contains

**`data/samples.csv`** (Kyle to Karl and Arnine): one row per storm per 6-hourly time that passes every filter. About 41,600 rows from about 2,160 storms, RI rate about 7.5%. No missing values. The 24 h-ahead helper columns are dropped before saving.

| Column | Meaning |
|---|---|
| `SID` | IBTrACS storm ID |
| `SEASON` | Season year, used for the split |
| `ISO_TIME` | Record time (UTC) |
| `LAT`, `LON` | Position (degrees) |
| `USA_WIND` | Current JTWC maximum sustained wind (kt) |
| `DIST2LAND` | Distance to land (km) |
| `dw6`, `dw12`, `dw24` | Wind change over the past 6, 12 and 24 h (kt) |
| `dlat6`, `dlon6` | Position change over the past 6 h (degrees) |
| `month` | Month of `ISO_TIME` (1 to 12) |
| `RI` | 1 if wind rises by 30 kt or more in the next 24 h, else 0 |

**`common.py`** (Kyle to Karl and Arnine):
- `FEATURES`: the 10 feature columns above (everything except `SID`, `SEASON`, `ISO_TIME` and `RI`)
- `TRAIN_END = 2012` and `SEED = 0`
- `load_samples()`: returns `data/samples.csv` as a DataFrame
- `recall_at_fpr(y_true, scores, max_fpr=0.10)`: returns the best recall while the false-alarm rate stays at most `max_fpr`
- `threshold_at_fpr(y_true, scores, max_fpr=0.10)`: the score threshold at that same point

**`results/results.csv`** (Karl to Arnine): scores on the test seasons, 2013 onward, with the settings chosen on 2009–2012. Five rows. `results/results_fixed.csv` is the same split with the settings from before that search.

| Column | Meaning |
|---|---|
| `model` | `persistence`, `logistic_regression`, `random_forest`, `gradient_boosting` or `climatology` (one row each) |
| `roc_auc` | ROC-AUC |
| `pr_auc` | PR-AUC (average precision) |
| `recall_at_10fpr` | Recall at a 10% false-alarm rate |
| `base_rate` | Test-set RI rate, the PR-AUC floor (same on every row) |

**`figs/pr_curve.png`** (Karl to Arnine): precision against recall on the test seasons, with one curve per series (the three models, persistence and climatology), a dashed horizontal line at the base rate, and each PR-AUC in the legend. Climatology is violet (`#7c3aed`), clear of the blue, orange, green and gold already used.

**`results/rolling.csv`** (Arnine to the team): 18 rows, one per cut year (2000, 2004, 2008, 2012, 2016, 2020) for each of `gradient_boosting`, `persistence` and `climatology`. `results/rolling_fixed.csv` matches it, because the search kept the boosting settings.

| Column | Meaning |
|---|---|
| `cut` | Last training season |
| `test_seasons` | The 4 test seasons, for example `2001-2004` |
| `model` | `gradient_boosting`, `persistence` or `climatology` |
| `n_test` | Number of test rows |
| `roc_auc` | ROC-AUC |
| `pr_auc` | PR-AUC |
| `recall_at_10fpr` | Recall at a 10% false-alarm rate |
| `base_rate` | RI rate of the test block |

**`figs/rolling.png`** (Arnine to the team): PR-AUC for each test block, with one line each for gradient boosting, persistence and climatology, and a line for the block's base rate.

**Deck in Canva, exported as a PDF to `slides/`** (Arnine to the team): 10 minutes covering the problem, data and split, models, results (`results.csv` table and `pr_curve.png`), rolling check (`rolling.png`), and limits and conclusion, with backup slides for statistics and Q&A.

**Final integration** (Kyle to the team): from a fresh clone of `main`, `python 01_prep.py && python 02_models.py && python 03_rolling.py` regenerates `results/results.csv`, `results/results_fixed.csv`, `figs/pr_curve.png`, `results/rolling.csv`, `results/rolling_fixed.csv` and `figs/rolling.png`. The CSVs must match the committed ones (a different machine can change at most the last digit of a score; the committed values stay) and the figures must match visually, since PNG bytes differ between machines. `python 04_errors.py` must also print the same numbers as `docs/error_analysis.md`. The search is not part of that check: `TUNED_SETTINGS` is already filled in.

### Kyle: data prep and integration

- `common.py`: `FEATURES` (LAT, LON, USA_WIND, DIST2LAND, dw6, dw12, dw24, dlat6, dlon6, month), `TRAIN_END = 2012`, `SEED = 0`, `load_samples()`, `recall_at_fpr()`.
- `01_prep.py`: download the IBTrACS WP CSV if missing, keep main-track 6-hourly rows, drop rows without `USA_WIND` or `DIST2LAND`, build per-storm features from past rows only, require an exact 24 h gap to the label row, keep wind below 100 kt, set RI = 1 for a rise of 30 kt or more, save `data/samples.csv`.
- Sanity checks: about 41,600 samples from about 2,160 storms; RI rate near 7.5% overall, 7.1% in training, 9.8% in test. Confirm the 24 h gap filter removes rows where a record skips time.
- Quick EDA in `01_prep.py`: RI rate by season and by month and class balance (2 sanity plots saved to `figs/`).
- Share the `samples.csv` column list early so Karl and Arnine can start against a copy.
- Final integration: run `python 01_prep.py && python 02_models.py && python 03_rolling.py` from a fresh clone, confirm the CSVs match exactly and the figures match visually, then merge into `main`.

### Karl: models and metrics

- `02_models.py`: split by season (train through 2012, test 2013 onward, never shuffled).
- Persistence baseline: score = `dw24`, no fit.
- Three models. Headline settings were chosen on 2009–2012 and are not tuned on the test seasons. `FIXED_SETTINGS` keeps the comparison from before that search:
  - logistic regression: StandardScaler, balanced class weights, C=0.1 (fixed comparison C=0.3)
  - random forest: 300 trees, balanced class weights, min leaf 10, `max_features=1.0` (fixed comparison: min leaf 5, `sqrt`)
  - gradient boosting: HistGradientBoosting, 150 iterations, learning rate 0.05, 31 leaf nodes, early stopping off (the search kept this row)
- Metrics for every model: ROC-AUC, PR-AUC and recall at a 10% false-alarm rate, saved to `results/results.csv`, with the fixed-settings refit in `results/results_fixed.csv`.
- `figs/pr_curve.png`: PR curve for every model, with the test base rate labelled.
- `04_errors.py` and `docs/error_analysis.md`: which RI cases gradient boosting misses at a 10% false-alarm rate, what the false alarms look like, and which features matter.

### Arnine: rolling-origin check and slides

- `03_rolling.py`: cut years 2000, 2004, 2008, 2012, 2016 and 2020; train through each cut, test on the next 4 seasons.
- Compare gradient boosting (same settings as `02_models.py`) against persistence on ROC-AUC, PR-AUC and recall at a 10% false-alarm rate, and record each block's RI base rate in `results/rolling.csv`.
- `figs/rolling.png`: PR-AUC per block plotted next to the block's base rate. If the score moves with the base rate, say so on the slide.
- Fallback if time runs short: two blocks only (cuts 2008 and 2012).
- Slides in Canva, with a PDF export in `slides/`: a 10-minute deck (problem, data and split, models, results, rolling check, limits and conclusion), one idea per slide, statistics in backup slides for Q&A.

### Everyone

- Read the whole pipeline once; anyone can be asked about any stage in Q&A.
- Error analysis: which storms the model missed, and optionally feature importance from the forest or boosting model.
- Limits slide with the three caveats above.
- Two timed rehearsals under 10 minutes.

## Data citation

NOAA NCEI, International Best Track Archive for Climate Stewardship (IBTrACS), version v04r01.

NOAA OISST v2.1: Huang, B., C. Liu, V. Banzon, E. Freeman, G. Graham, B. Hankins, T. Smith, and H.-M. Zhang, 2021: Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1. *J. Climate*, **34**, 2923–2939, https://doi.org/10.1175/JCLI-D-20-0166.1. The daily analysis begins on 1 September 1981.

NCEP/NCAR Reanalysis 1: Kalnay, E., and Coauthors, 1996: The NCEP/NCAR 40-Year Reanalysis Project. *Bull. Amer. Meteor. Soc.*, **77**, 437–471.

The environment files are West Pacific subsets from NOAA PSL THREDDS. They are US government analyses and are not committed.

Real-time track estimates: JTWC a-decks (CARQ lines) from the NCAR Research Applications Laboratory Tropical Cyclone Guidance Project open a-deck archive, https://hurricanes.ral.ucar.edu/repository/data/adecks_open/. Not committed.

Published RI guidance cited in the comparison:

- Kaplan, J., and Coauthors, 2015: Evaluating environmental impacts on tropical cyclone rapid intensification predictability utilizing statistical models. *Wea. Forecasting*, **30**, 1374–1396, https://doi.org/10.1175/WAF-D-15-0032.1.
- Knaff, J. A., C. R. Sampson, and K. D. Musgrave, 2018: An operational rapid intensification prediction aid for the western North Pacific. *Wea. Forecasting*, **33**, 799–811.
- Knaff, J. A., C. R. Sampson, and B. R. Strahl, 2020: A tropical cyclone rapid intensification prediction aid for the Joint Typhoon Warning Center's areas of responsibility. *Wea. Forecasting*, **35**, https://doi.org/10.1175/WAF-D-19-0228.1.
