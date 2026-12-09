# Status

Last updated: 2026-12-09

Backlog: [GitHub issues](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done | |
| Shared constants | `common.py` | Kyle (done by Karl) | Done (PR #22) | |
| Data prep | `01_prep.py` | Kyle | Done (PR #3): 41,596 rows, 2,164 storms, seasons 1945-2024, RI 7.52%; #5 safe download, #6 `FEATURES` from `common.py`, #7 `DIST2LAND` guard and split check, #8 EDA figures and class balance, #27 `LAST_SEASON = 2024` | |
| Model comparison | `02_models.py` | Karl | Done (PR #2): `results/results.csv`, `figs/pr_curve.png`; regenerated under the pinned versions in #20 | |
| Rolling-origin check | `03_rolling.py` | Arnine | Done (PR #24): `results/rolling.csv`, `figs/rolling.png`; boosting beats persistence in all 5 blocks | |
| Error analysis | `04_errors.py` | Karl | Done (PR #26): prints the numbers in `docs/error_analysis.md` | |
| Results in README | `README.md` | Karl, Arnine | Done (PRs #23, #24) | |
| Pinned environment | `requirements.txt` | Kyle (done by Karl) | Done (PR #25): pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2, Python 3.12+ | |
| Team decisions | `DECISIONS.md` | All | Done (#17): entries 15-20 | |
| Integration | | Kyle | Done (#20): fresh clone, pinned install, all four stages regenerate the committed tables and figures and `04_errors.py` matches `docs/error_analysis.md` | |

## Next

1. Kyle: merge `final-integration` into `main`, then close #20.
2. Arnine: finish the deck in `slides/` and run the two timed rehearsals (PLAN.md step 8).

## Blockers

None.
