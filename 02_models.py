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

# TODO
# 1. Time split: train on SEASON <= TRAIN_END, test on later seasons; never shuffle rows
# 2. Persistence baseline: score = dw24, no fit
# 3. Three models in one dict with fixed settings, no tuning on test seasons:
#    - logistic regression: StandardScaler + C=0.3, class_weight="balanced"
#    - random forest: 300 trees, min_samples_leaf=5, class_weight="balanced"
#    - gradient boosting: HistGradientBoosting, max_iter=150, learning_rate=0.05
# 4. Fit on train, score test: ROC-AUC, PR-AUC, recall at 10% FPR; save results/results.csv
# 5. PR curve for every model with the test base rate line; save figs/pr_curve.png
