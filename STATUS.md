# Status

Last updated: 2026-12-09

Backlog: [GitHub issues](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done | |
| Shared constants | `common.py` | Kyle (done by Karl) | Done (PR #22) | |
| Data prep | `01_prep.py` | Kyle | Done (PR #3): 41,596 rows, 2,164 storms, RI 7.52% | #5, #6, #7, #8 |
| Model comparison | `02_models.py` | Karl | Done (PR #2): `results/results.csv`, `figs/pr_curve.png` | |
| Rolling-origin check | `03_rolling.py` | Arnine | Done (PR #24): `results/rolling.csv`, `figs/rolling.png`; boosting beats persistence in all 5 blocks | |
| Error analysis | `04_errors.py` | Karl | Done: prints the numbers in `docs/error_analysis.md` | #18 |
| Results in README | `README.md` | Karl, Arnine | Done (PRs #23, #24) | |
| Pinned environment | `requirements.txt` | Kyle (done by Karl) | Versions pinned (PR #25), Python 3.12+; Karl and Arnine reran | #19 |
| Team decisions | | All | Column names fixed by the merged outputs; the rest open | #17 |
| Integration | | Kyle | Not started | #20 |

## Next

1. Kyle: pull `main` into `prep`, reinstall from `requirements.txt` and rerun once (#19), then #6, comment A on #7 (`LAST_SEASON = 2024`) and #5 in one PR.
2. Team: settle #17. Any change to the data means every stage reruns and every result table changes.
3. Kyle and Arnine: read `docs/error_analysis.md`, then close #18.
4. Kyle: #8 after #17, then the fresh-clone run (#20), which now includes `04_errors.py`.

## Blockers

None. #17 is the main risk.
