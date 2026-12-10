"""Shared constants and helpers imported by 01_prep.py, 02_models.py, 03_rolling.py and 04_errors.py.

FEATURES, TRAIN_END and SEED are defined only here. Change them here, never in the stage scripts.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

FEATURES = ["LAT", "LON", "USA_WIND", "DIST2LAND", "dw6", "dw12", "dw24", "dlat6", "dlon6", "month"]

TRAIN_END = 2012
SEED = 0


def load_samples(path: str = "data/samples.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[fpr <= max_fpr].max())


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    """Threshold for the largest recall whose false-alarm rate is still at most max_fpr.

    Same point on the ROC curve as recall_at_fpr. Higher scores are treated as more likely RI.
    """
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    allowed = np.where(fpr <= max_fpr)[0]
    best = allowed[np.argmax(tpr[allowed])]
    return float(thresholds[best])
