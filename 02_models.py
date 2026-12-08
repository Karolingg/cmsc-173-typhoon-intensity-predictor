"""Stage 2: compare three models against the persistence baseline on a single time split.

Reads:  data/samples.csv
Writes: results/results.csv, figs/pr_curve.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURES, SEED, TRAIN_END, load_samples, recall_at_fpr

SAMPLES_PATH = "data/samples.csv"
RESULTS_PATH = Path("results/results.csv")

# TODO(#12): use FEATURES from common.py once #4 lands
MODEL_FEATURES = ["LAT", "LON", "USA_WIND", "DIST2LAND", "dw6", "dw12", "dw24", "dlat6", "dlon6", "month"]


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


def evaluate(y_true: pd.Series, scores: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        # TODO(#12): recall_at_fpr(y_true, scores, 0.10) once #4 lands
        "recall_at_10fpr": float("nan"),
    }


def build_models() -> dict[str, BaseEstimator]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, random_state=SEED
        ),
    }


def score_all(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    scores = {"persistence": persistence_scores(test).to_numpy()}
    for name, model in build_models().items():
        model.fit(train[MODEL_FEATURES], train.RI)
        scores[name] = model.predict_proba(test[MODEL_FEATURES])[:, 1]
    return scores


def results_table(y_true: pd.Series, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    table = pd.DataFrame([{"model": name, **evaluate(y_true, s)} for name, s in scores.items()])
    table["base_rate"] = y_true.mean()
    return table.round(3)


def main() -> None:
    # TODO(#12): replace with load_samples() once #4 lands
    samples = pd.read_csv(SAMPLES_PATH)
    train, test = split_by_season(samples)
    describe("train", train)
    describe("test", test)

    table = results_table(test.RI, score_all(train, test))
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    print(table.to_string(index=False))
    print(f"Saved {RESULTS_PATH}")


# TODO
# 5. PR curve for every model with the test base rate line; save figs/pr_curve.png

if __name__ == "__main__":
    main()
