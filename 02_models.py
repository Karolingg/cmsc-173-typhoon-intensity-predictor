"""Stage 2: compare three models against the persistence baseline on a single time split.

Reads:  data/samples.csv
Writes: results/results.csv, figs/pr_curve.png
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURES, SEED, TRAIN_END, load_samples, recall_at_fpr

SAMPLES_PATH = "data/samples.csv"


def split_by_season(samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = samples[samples.SEASON <= TRAIN_END]
    test = samples[samples.SEASON > TRAIN_END]
    return train, test


def describe(name: str, part: pd.DataFrame) -> None:
    print(
        f"{name}: {len(part)} rows, {part.SID.nunique()} storms, "
        f"seasons {part.SEASON.min()}-{part.SEASON.max()}, RI rate {part.RI.mean():.3f}"
    )


def persistence_scores(test: pd.DataFrame) -> pd.Series:
    return test.dw24


def evaluate(y_true: pd.Series, scores: pd.Series) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


def main() -> None:
    # TODO: replace with load_samples() once common.py is filled in
    samples = pd.read_csv(SAMPLES_PATH)
    train, test = split_by_season(samples)
    describe("train", train)
    describe("test", test)

    metrics = evaluate(test.RI, persistence_scores(test))
    print(f"persistence: ROC-AUC {metrics['roc_auc']:.3f}, PR-AUC {metrics['pr_auc']:.3f}")


# TODO
# 3. Three models in one dict with fixed settings, no tuning on test seasons:
#    - logistic regression: StandardScaler + C=0.3, class_weight="balanced"
#    - random forest: 300 trees, min_samples_leaf=5, class_weight="balanced"
#    - gradient boosting: HistGradientBoosting, max_iter=150, learning_rate=0.05
# 4. Fit on train, score test: ROC-AUC, PR-AUC, recall at 10% FPR; save results/results.csv
# 5. PR curve for every model with the test base rate line; save figs/pr_curve.png

if __name__ == "__main__":
    main()
