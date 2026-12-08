# Status

Last updated: 2026-12-08

Backlog: [GitHub issues](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done (merged into `main`) | |
| Shared constants | `common.py` | Kyle (done by Karl) | Done (PR #22 merged) | |
| Data prep | `01_prep.py` | Kyle | Done (PR #3 merged): 41,596 rows, 2,164 storms, RI 7.52% | #5, #6, #7, #8 |
| Model comparison | `02_models.py` | Karl | Done (PR #2 merged): `results/results.csv`, `figs/pr_curve.png` | |
| Rolling-origin check | `03_rolling.py` | Arnine | Done on `rolling` (not yet merged): `results/rolling.csv`, `figs/rolling.png`; boosting beats persistence in all 5 blocks | #14, #15 |
| Results in README | `README.md` | Karl | Model comparison and rolling check done | #13 |
| Team | | All | Error analysis written (`docs/error_analysis.md`); #17 open | #17, #18 |
| Integration | | Kyle | Not started | #19, #20 |

## Next

1. Kyle: pull `main` into `prep`, then #6, comment A on #7 (`LAST_SEASON = 2024`) and #5 in one PR.
2. Karl: team review of `docs/error_analysis.md` (#18); finish #13 once #15 lands.
3. Arnine: #14 and #15, using `FEATURES`, `load_samples()` and the gradient boosting settings from `02_models.py`.
4. Team: settle #17.

## Blockers

None.
