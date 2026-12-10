# Error analysis (#18)

Gradient boosting on the test seasons 2013–2024 (6,077 rows, 341 storms, 594 RI cases, base rate 9.8%), using the settings in `02_models.py`. Those boosting settings are the row the 2009–2012 search kept, so the breakdowns below match the fixed-settings run. The warning threshold is the one that gives a 10% false-alarm rate (score ≥ 0.144).

## At a 10% false-alarm rate

| | Count |
|---|---|
| RI cases caught | 356 of 594 (recall 59.9%) |
| RI cases missed | 238 |
| Warnings issued | 902, of which 356 were RI (precision 39.5%) |
| RI storms with at least one warning during RI | 97 of 138 (70.3%) |

## Which RI cases are missed

**1. RI that has not started yet (the main limitation).** The model mostly catches RI that is already underway.

| Wind change over the past 24 h | RI cases | Recall |
|---|---|---|
| ≤ 0 kt (steady or weakening) | 41 | 12.2% |
| 1–9 kt | 45 | 8.9% |
| 10–19 kt | 170 | 46.5% |
| ≥ 20 kt | 338 | 79.3% |

Only 33.3% of storms get a warning at their **first** RI time step, against 59.9% of all RI time steps. Caught cases had a median past-24 h change of +25 kt; missed cases +10 kt.

**2. Weak systems.** Depressions below 35 kt: 36 RI cases, recall 2.8%. Storms (35–63 kt): 60.3%. Typhoons (64–99 kt): 67.7%.

**3. Near land and further north.**

| Group | RI cases | Recall |
|---|---|---|
| Within 200 km of land | 31 | 16.1% |
| 200–499 km | 105 | 48.6% |
| 500 km or more | 458 | 65.5% |
| 20–30°N | 102 | 29.4% |
| 10–20°N | 440 | 66.8% |

**4. Early season.** January–May: recall 44.4% (45 cases), against 65.9% in September–October (252 cases).

## What the false alarms look like

Of the 546 false alarms, the actual wind 24 h later is known for 91.0%. Of those, 80.9% did intensify and 33.4% rose by 20–29 kt, just short of the 30 kt line. Only 9.1% weakened. Most false alarms were storms that did intensify, a third of them by nearly enough to count as RI; they are not random noise.

## Which features matter

Permutation importance on the test seasons (drop in PR-AUC when a feature is shuffled, mean of 10 repeats):

| Feature | Gradient boosting | Random forest |
|---|---|---|
| LAT | 0.162 | 0.127 |
| USA_WIND | 0.105 | 0.100 |
| dw12 | 0.088 | 0.120 |
| LON | 0.085 | 0.078 |
| dw6 | 0.052 | 0.046 |
| DIST2LAND | 0.031 | 0.024 |
| dw24 | 0.022 | 0.017 |
| month | 0.020 | 0.017 |
| dlon6 | 0.019 | 0.011 |
| dlat6 | 0.009 | 0.002 |

Shuffled one at a time, latitude matters most for both models. For gradient boosting, current wind is next. For the tuned forest, `dw12` is next and current wind is third. The three wind-change features are strongly correlated, so shuffling one at a time splits their credit and `dw24` looks small. Shuffled together, they cost more than any single feature: about as much as position in gradient boosting, and slightly more than position in the random forest:

| Shuffled together | Gradient boosting | Random forest |
|---|---|---|
| `dw6`, `dw12`, `dw24` (recent wind change) | 0.214 | 0.201 |
| `LAT`, `LON` (position) | 0.222 | 0.191 |

Recent wind change and position carry most of the signal. Position likely stands in for the ocean and atmosphere conditions that best-track data does not contain.

## Random forest vs gradient boosting

At their own 10% false-alarm thresholds the two models give the same warning on 95.4% of test rows, and their scores correlate at 0.869. The warnings still overlap. Gradient boosting ranks RI cases higher: its PR-AUC lead excludes zero in `results/intervals.csv`. The fixed-settings forest, before the 2009–2012 search, was the near-tie.

## Caveats (for the README and Q&A)

1. **Best-track winds are revised after each season.** Features use the final, cleaned winds, which are better than what a forecaster has in real time, so these scores are optimistic for live use.
2. **The RI rate differs between train and test:** 7.1% in 1945–2012 against 9.8% in 2013–2024. PR-AUC depends on the base rate, so compare it against the floor (9.8%), not across periods.
3. **This is a 24-hour warning, not a long-range forecast.** And within 24 hours, the model mostly recognises RI already in progress: recall is 79% when the storm has gained 20 kt or more in the past day, but 9–12% when it has not started intensifying.

## Onset only

An onset is the first row of an RI episode: a run of RI rows with no non-RI sample of that storm between them. Negatives are rows outside an episode whose past 24 h wind change is under 10 kt. Rows later in an episode, and non-RI rows that have already gained 10 kt, are left out. The fitted models are the ones from the sections above. `gradient_boosting_onset` is a separate gradient boosting model trained on this label.

Test subset: 3,590 rows, 166 onsets, 3,424 negatives, base rate 4.6%.

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Persistence | 0.893 | 0.745 | 0.717 |
| Logistic regression | 0.864 | 0.525 | 0.663 |
| Random forest | 0.884 | 0.504 | 0.645 |
| Gradient boosting | 0.905 | 0.512 | 0.717 |
| Gradient boosting trained on onset | 0.944 | 0.817 | 0.831 |

Persistence leads the headline models on PR-AUC. That lead is built into the subset: 119 of the 166 onsets have already gained 10 kt, and every negative is under 10 kt, so those onsets sit above every negative when the score is `dw24`.

Restricted to rows still under 10 kt (47 onsets, base rate 1.4%), recent wind change has nothing left to rank on:

| Model | ROC-AUC | PR-AUC | Recall at 10% false-alarm rate |
|---|---|---|---|
| Persistence | 0.623 | 0.021 | 0.000 |
| Logistic regression | 0.659 | 0.044 | 0.255 |
| Random forest | 0.784 | 0.076 | 0.404 |
| Gradient boosting | 0.785 | 0.066 | 0.447 |
| Gradient boosting trained on onset | 0.802 | 0.104 | 0.404 |

Gradient boosting catches 21 of those 47 onsets at a 10% false-alarm rate (recall 0.447). Training on the onset label raises PR-AUC from 0.066 to 0.104 and does not raise that recall. The headline model has some signal before a 10 kt rise, and it is a small one.

## How these numbers were produced

Run `python 04_errors.py` from the repo root to print every number in this document (about 15 seconds). It reuses the models, settings and split from `02_models.py`. The breakdowns use `data/samples.csv`; the actual 24 h wind change for false alarms comes from matching each row to the same storm's row 24 h later in `samples.csv`.
