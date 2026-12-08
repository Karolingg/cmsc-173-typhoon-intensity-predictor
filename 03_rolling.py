"""Stage 3: rolling-origin check of gradient boosting against persistence across 4-season blocks.

Reads:  data/samples.csv
Writes: results/rolling.csv, figs/rolling.png
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from common import FEATURES, SEED, load_samples

# TODO
# 1. Loop over cut years 2000, 2004, 2008, 2012, 2016
# 2. Train on SEASON <= cut, test on the next 4 seasons
# 3. Gradient boosting (same fixed settings as 02_models.py) vs persistence (dw24)
# 4. Record cut, ROC-AUC, PR-AUC and the block's RI base rate; save results/rolling.csv
# 5. Plot PR-AUC per block against the base rate; save figs/rolling.png
