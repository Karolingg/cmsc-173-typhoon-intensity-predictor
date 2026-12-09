# Status

Last updated: 2026-12-09

Backlog: [GitHub issues](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done | |
| Shared constants | `common.py` | Kyle (done by Karl) | Done (PR #22) | |
| Data prep | `01_prep.py` | Kyle | Done (PR #3): 41,596 rows, 2,164 storms, RI 7.52%; #7 added the `DIST2LAND` guard, the train/test check and trimmed comments, output unchanged; #6 dropped the duplicate `FEATURE_COLUMNS` so the columns come from `common.FEATURES`, output unchanged; #8 added the two EDA figures in `figs/` and the class-balance print, output unchanged | #5, #27 |
| Model comparison | `02_models.py` | Karl | Done (PR #2): `results/results.csv`, `figs/pr_curve.png` | |
| Rolling-origin check | `03_rolling.py` | Arnine | Done (PR #24): `results/rolling.csv`, `figs/rolling.png`; boosting beats persistence in all 5 blocks | |
| Error analysis | `04_errors.py` | Karl | Done (PR #26): prints the numbers in `docs/error_analysis.md`; README caveats updated | #18 |
| Results in README | `README.md` | Karl, Arnine | Done (PRs #23, #24) | |
| Pinned environment | `requirements.txt` | Kyle (done by Karl) | Versions pinned (PR #25), Python 3.12+; Karl and Arnine reran | #19 |
| Team decisions | `DECISIONS.md` | All | Done (#17): no majority row, EDA in `01_prep.py`, data scope kept as is (entries 15-19) | |
| Integration | | Kyle | Not started | #20 |

## Next

1. Kyle: pull `main` into `prep`, reinstall from `requirements.txt` and rerun once (#19), then #5 and #27 (`LAST_SEASON = 2024`) in one PR. Output must stay 41,596 rows.
2. Kyle and Arnine: read `docs/error_analysis.md`, then close #18.
3. Kyle: fresh-clone run (#20), including `04_errors.py`.

## Blockers

None.
