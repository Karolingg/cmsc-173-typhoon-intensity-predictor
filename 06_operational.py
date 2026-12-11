"""Stage 6: recall when the 10% false-alarm threshold is fixed before the test seasons.

Reads:  data/samples.csv
Writes: results/operational_recall.csv

results.csv recall_at_10fpr picks its threshold on the test seasons, which is the right
comparison of models but a slightly optimistic statement of what a warning system would
catch. Here the threshold is chosen on out-of-fold training scores, then applied unchanged
to 2013-2024. The comparison metric is left as it is.

The false-alarm ratio (false alarms over all warnings) and the Peirce skill score (recall
minus false-alarm rate) at that threshold are the scores published RI guidance reports.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from common import FEATURES, load_samples, recall_at_fpr, threshold_at_fpr

RESULTS_PATH = Path("results/operational_recall.csv")
N_SPLITS = 5
MODEL_ORDER = ("persistence", "logistic_regression", "random_forest", "gradient_boosting")


def load_stage(filename: str, name: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rates_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    called = np.asarray(scores) >= threshold
    positive = np.asarray(y_true) == 1
    recall = float(called[positive].mean())
    false_alarm = float(called[~positive].mean())
    return recall, false_alarm


def false_alarm_ratio(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    called = np.asarray(scores) >= threshold
    return float((np.asarray(y_true)[called] == 0).mean())


def out_of_fold_scores(train: pd.DataFrame, name: str, models_stage: ModuleType) -> np.ndarray:
    """Scores on training rows the model did not fit.

    Five folds, grouped by storm, so a storm is never used both to fit the fold and to set
    the threshold. Persistence has nothing to fit, so its score is dw24 on every row.
    """
    scores = np.full(len(train), np.nan)
    splitter = GroupKFold(n_splits=N_SPLITS)
    for train_idx, val_idx in splitter.split(train, train.RI, train.SID):
        if set(train.iloc[train_idx].SID) & set(train.iloc[val_idx].SID):
            raise RuntimeError(f"{name}: a storm sits on both sides of a fold")
        if name == "persistence":
            scores[val_idx] = train.iloc[val_idx].dw24.to_numpy()
            continue
        model = clone(models_stage.build_models()[name])
        fold = train.iloc[train_idx]
        model.fit(fold[FEATURES], fold.RI)
        scores[val_idx] = model.predict_proba(train.iloc[val_idx][FEATURES])[:, 1]
    if np.isnan(scores).any():
        raise RuntimeError(f"{name}: out-of-fold scores do not cover the training rows")
    return scores


def test_scores(train: pd.DataFrame, test: pd.DataFrame, name: str, models_stage: ModuleType) -> np.ndarray:
    if name == "persistence":
        return test.dw24.to_numpy()
    model = models_stage.build_models()[name]
    model.fit(train[FEATURES], train.RI)
    return model.predict_proba(test[FEATURES])[:, 1]


def main() -> None:
    models_stage = load_stage("02_models.py", "models_stage")
    samples = load_samples()
    train, test = models_stage.split_by_season(samples)
    headline = pd.read_csv(models_stage.RESULTS_PATH).set_index("model")
    rows = []
    for name in MODEL_ORDER:
        print(f"{name}: choosing the threshold on {N_SPLITS}-fold out-of-fold training scores")
        train_scores = out_of_fold_scores(train, name, models_stage)
        threshold = threshold_at_fpr(train.RI.to_numpy(), train_scores, models_stage.MAX_FPR)
        train_recall, train_fpr = rates_at_threshold(train.RI.to_numpy(), train_scores, threshold)
        held_out = test_scores(train, test, name, models_stage)
        test_recall, test_fpr = rates_at_threshold(test.RI.to_numpy(), held_out, threshold)
        test_far = false_alarm_ratio(test.RI.to_numpy(), held_out, threshold)
        comparison = recall_at_fpr(test.RI.to_numpy(), held_out, models_stage.MAX_FPR)
        expected = float(headline.loc[name, "recall_at_10fpr"])
        if float(pd.Series([comparison]).round(3).iloc[0]) != expected:
            raise SystemExit(
                f"{name} recall_at_10fpr is {comparison:.3f}, but results.csv has {expected:.3f}"
            )
        rows.append(
            {
                "model": name,
                "threshold": threshold,
                "train_recall": train_recall,
                "train_fpr": train_fpr,
                "test_recall": test_recall,
                "test_fpr": test_fpr,
                "test_far": test_far,
                "test_peirce": test_recall - test_fpr,
                "recall_at_10fpr": comparison,
            }
        )
        print(
            f"  threshold {threshold:.4f}; train FPR {train_fpr:.3f}, recall {train_recall:.3f}; "
            f"test FPR {test_fpr:.3f}, recall {test_recall:.3f}, false-alarm ratio {test_far:.3f} "
            f"(comparison recall_at_10fpr {comparison:.3f})"
        )

    table = pd.DataFrame(rows)
    for column in (
        "train_recall", "train_fpr", "test_recall", "test_fpr",
        "test_far", "test_peirce", "recall_at_10fpr",
    ):
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    table["threshold"] = table["threshold"].map(lambda value: f"{value:.4f}")
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
