# Status

Last updated: 2026-12-08

Backlog: [GitHub issues #4 to #21](https://github.com/Karolingg/cmsc-173-typhoon-intensity-predictor/issues)

| Stage | File | Owner | Status | Open issues |
|---|---|---|---|---|
| Project structure | all | Karl | Done (merged into `main`) | |
| Shared constants | `common.py` | Kyle | Skeleton only | #4 |
| Data prep | `01_prep.py` | Kyle | Done (PR #3 merged): 41,596 rows, 2,164 storms, RI 7.52% | #5, #6, #7, #8 |
| Model comparison | `02_models.py` | Karl | In progress on `models` (draft PR #2): split and persistence baseline done | #9, #10, #11, #12 |
| Rolling-origin check | `03_rolling.py` | Arnine | Skeleton only | #14, #15 |
| Results in README | `README.md` | Karl | TBD | #13 |
| Slides | `slides/` | Arnine | Not started | #16 |
| Team | | All | Not started | #17, #18, #21 |
| Integration | | Kyle | Not started | #19, #20 |

## Next

1. Kyle: #4 (`common.py`), then #5 and #6 in one PR.
2. Karl: #9, #10 and #11 on `models`.
3. Arnine: #14 can start now with `pd.read_csv("data/samples.csv")` until #4 lands.
4. Team: settle #17 at the next meeting.

## Blockers

- #4 blocks the recall-at-10%-FPR metric in `02_models.py` and `03_rolling.py`.
