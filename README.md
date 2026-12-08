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
02_models.py       data/samples.csv -> results/results.csv, figs/pr_curve.png
03_rolling.py      data/samples.csv -> results/rolling.csv, figs/rolling.png
data/              raw CSV and samples.csv (git-ignored, regenerate with 01_prep.py)
results/           small CSV tables for the slides (committed)
figs/              PNG figures for the slides (committed)
slides/            presentation deck
docs/              supporting documents
```

## How to run

```
pip install -r requirements.txt
python 01_prep.py
python 02_models.py
python 03_rolling.py
```

`01_prep.py` downloads the IBTrACS file (about 115 MB) into `data/` on first run.

## Design

| Item | Choice |
|---|---|
| Data | NOAA IBTrACS v04r01 West Pacific, main track, 6-hourly rows, JTWC wind (`USA_WIND`) |
| Label | RI = 1 if wind rises by 30 kt or more over the next 24 h (exact 24 h gap, current wind below 100 kt) |
| Features | LAT, LON, USA_WIND, DIST2LAND, wind change over 6/12/24 h, position change over 6 h, month |
| Split | Train on seasons through 2012, test on 2013 onward; rolling-origin check over 4-season blocks |
| Models | Logistic regression, random forest, gradient boosting; persistence baseline (24 h wind change as score) |
| Metrics | ROC-AUC, PR-AUC (base rate is the floor), recall at a 10% false-alarm rate |

## Results

TBD, filled after the scripts run.

## Caveats

- Best-track winds are revised after each storm, so the data is cleaner than what a forecaster sees in real time.
- The RI rate differs between the training and test seasons, which shifts the PR-AUC floor.
- The task is a 24-hour warning, not a long-range forecast.

## Team and ownership

| Member | Owns |
|---|---|
| Kyle | `common.py`, `01_prep.py` |
| Karl | `02_models.py` |
| Arnine | `03_rolling.py`, slides |

## Data citation

NOAA NCEI, International Best Track Archive for Climate Stewardship (IBTrACS), version v04r01.
