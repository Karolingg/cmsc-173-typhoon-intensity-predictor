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
