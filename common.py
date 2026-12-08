"""Shared constants and helpers imported by 02_models.py and 03_rolling.py.

FEATURES, TRAIN_END and SEED are defined only here. Change them here, never in the stage scripts.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

# TODO: fill with the agreed samples.csv feature columns:
# LAT, LON, USA_WIND, DIST2LAND, dw6, dw12, dw24, dlat6, dlon6, month
FEATURES: list[str] = []

TRAIN_END = 2012
SEED = 0


def load_samples(path: str = "data/samples.csv") -> pd.DataFrame:
    pass


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    pass
