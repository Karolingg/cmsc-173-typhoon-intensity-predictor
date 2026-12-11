# Status

Last updated: 2026-12-11

Backlog: [GitHub issues](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done | |
| Shared constants | `common.py` | Kyle (done by Karl) | Done (PR #22) | |
| Data prep | `01_prep.py` | Kyle | Done (PR #3): 41,596 rows, 2,164 storms, seasons 1945-2024, RI 7.52%; #5 safe download, #6 `FEATURES` from `common.py`, #7 `DIST2LAND` guard and split check, #8 EDA figures and class balance, #27 `LAST_SEASON = 2024` | |
| Model comparison | `02_models.py` | Karl | Done (PR #2): `results/results.csv`, `figs/pr_curve.png` | |
| Rolling-origin check | `03_rolling.py` | Arnine | Done (PRs #24, #34): `results/rolling.csv`, `figs/rolling.png`; 6 blocks (2001–2024) with `recall_at_10fpr` added (DECISIONS.md 21); boosting beats persistence in every block on all three metrics | |
| Error analysis | `04_errors.py` | Karl | Done (PR #26): prints the numbers in `docs/error_analysis.md` | |
| Results in README | `README.md` | Karl, Arnine | Done (PRs #23, #24) | |
| Pinned environment | `requirements.txt` | Kyle (done by Karl) | Done (PR #25): pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2; #42 adds scipy 1.18.1 and certifi 2026.11.20. Python 3.12+ | |
| Team decisions | `DECISIONS.md` | All | Done (#17): entries 15-20; entry 21 with PR #34 | |
| Integration | | Kyle | Done (#20, PR #33): fresh clone, pinned install, all four stages rerun; CSVs match exactly, figures match visually, and `04_errors.py` matches `docs/error_analysis.md` | |

## Next

Every issue in the original plan is closed. What remains is the presentation (not tracked as issues):

1. Present from Karl's copy of the Canva deck ("Copy of CMSC 173"), and export it as a PDF to `slides/` after the talk.
2. Everyone: prepare for the 5-minute Q&A on every stage.

Post-presentation improvements are tracked in #45 (#36-#44). #36 is done (storm-level intervals). #37 is done (operational recall). #38 is done (reliability curve). #39 is done (climatology row). #40 is done (onset-only numbers in `docs/error_analysis.md`). #41 is done (settings chosen on 2009-2012; headline in `results/results.csv`, fixed comparison in `results/results_fixed.csv`). The forest's validation gain did not hold on 2013-2024. Boosting's chosen settings are the pre-search ones, so `rolling.csv` is unchanged. #42 is done (previous-day SST, 200-850 hPa shear and mid-level humidity on 1982-2024; both feature sets retuned on 2009-2012; `results/results.csv` unchanged). On the same 2013-2024 rows, boosting PR-AUC rises from 0.458 to 0.501. The PR-AUC gains exclude zero. Recall at a 10% false-alarm rate does not. Ocean heat content is not included. #43 is done (`10_realtime.py`: JTWC real-time CARQ estimates for 2021-2024; boosting PR-AUC 0.455 on best tracks against 0.442 on real-time inputs, interval includes zero). #44 is done (README comparison with Kaplan et al. 2015 and RIPA; false-alarm ratio, Peirce and Brier skill columns added). Every improvement issue in #45 is done.

## Blockers

None.
