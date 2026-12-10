"""Stage 2: compare three models against the persistence baseline on a single time split.

Reads:  data/samples.csv
Writes: results/results.csv, results/results_fixed.csv, figs/pr_curve.png

`python 02_models.py --search` writes results/tuning.csv from seasons through 2012 only.
It does not score 2013-2024. The chosen settings are then hardcoded in TUNED_SETTINGS.
"""

import sys
from itertools import product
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

RESULTS_PATH = Path("results/results.csv")
FIXED_RESULTS_PATH = Path("results/results_fixed.csv")
TUNING_PATH = Path("results/tuning.csv")
FIGURE_PATH = Path("figs/pr_curve.png")
MAX_FPR = 0.10
# Validation window inside the training seasons. 2013-2024 is not used to choose settings.
FIT_END = 2008

# Declared before the search is run. Selection is validation PR-AUC. On an exact tie, the
# fixed setting wins, then the smaller model (C closer to 0.3, larger min_samples_leaf,
# smaller max_features, smaller learning_rate, max_iter and max_leaf_nodes).
SEARCH = {
    "logistic_regression": {"C": [0.03, 0.1, 0.3, 1.0, 3.0]},
    "random_forest": {
        "min_samples_leaf": [2, 5, 10, 20],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "gradient_boosting": {
        "learning_rate": [0.05, 0.1],
        "max_iter": [100, 150, 300],
        "max_leaf_nodes": [15, 31, 63],
    },
}
FIXED_SETTINGS = {
    "logistic_regression": {"C": 0.3},
    "random_forest": {"min_samples_leaf": 5, "max_features": "sqrt"},
    "gradient_boosting": {"learning_rate": 0.05, "max_iter": 150, "max_leaf_nodes": 31},
}
# Winners from results/tuning.csv, chosen on 2009-2012 PR-AUC before any 2013-2024 score.
# max_features is the float 1.0 (every feature). An int 1 would mean one feature.
# Gradient boosting's winner is the fixed setting.
TUNED_SETTINGS = {
    "logistic_regression": {"C": 0.1},
    "random_forest": {"min_samples_leaf": 10, "max_features": 1.0},
    "gradient_boosting": {"learning_rate": 0.05, "max_iter": 150, "max_leaf_nodes": 31},
}

DISPLAY_NAMES = {
    "persistence": "Persistence (24 h wind change)",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "climatology": "Climatology (latitude, month, wind)",
}
# Violet is the fifth series. It stays clear of the blue, orange, green and gold already used.
CLIMATOLOGY_COLOR = "#7c3aed"
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", CLIMATOLOGY_COLOR]
MIN_CELL = 40
LAT_BAND_DEGREES = 5
WIND_EDGES = [0, 35, 64, 100]
WIND_LABELS = ["<35", "35-63", "64-99"]
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"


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


def climatology_frame(frame: pd.DataFrame) -> pd.DataFrame:
    wind_band = pd.cut(frame.USA_WIND, bins=WIND_EDGES, labels=WIND_LABELS, right=False)
    if wind_band.isna().any():
        raise ValueError("USA_WIND falls outside the climatology bands <35, 35-63 and 64-99 kt")
    return pd.DataFrame(
        {
            "lat_band": (np.floor(frame.LAT.to_numpy() / LAT_BAND_DEGREES) * LAT_BAND_DEGREES).astype(int),
            "month": frame.month.to_numpy().astype(int),
            "wind_band": wind_band.astype(str).to_numpy(),
        },
        index=frame.index,
    )


def climatology_scores(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Training RI rate of the test row's latitude band, month and wind band.

    A cell with fewer than MIN_CELL training rows falls back, in order, to latitude and wind,
    then wind alone, then the training RI rate. The minimum is fixed from the training cells
    (their median size is about 50), not from the test scores.
    """
    train_cells = climatology_frame(train)
    test_cells = climatology_frame(test)
    train_cells["RI"] = train.RI.to_numpy()
    scores = np.full(len(test), float(train.RI.mean()))
    source = np.full(len(test), "global", dtype=object)
    levels = (
        (["wind_band"], "wind"),
        (["lat_band", "wind_band"], "lat_wind"),
        (["lat_band", "month", "wind_band"], "lat_month_wind"),
    )
    for keys, label in levels:
        grouped = train_cells.groupby(keys, observed=True).RI.agg(rate="mean", n="size")
        grouped = grouped[grouped.n >= MIN_CELL]
        index = pd.MultiIndex.from_frame(test_cells[keys]) if len(keys) > 1 else test_cells[keys[0]]
        rates = grouped.rate.reindex(index)
        ok = rates.notna().to_numpy()
        scores[ok] = rates.to_numpy()[ok]
        source[ok] = label
    counts = pd.Series(source).value_counts().to_dict()
    print(
        "climatology fallback: "
        + ", ".join(f"{label} {counts.get(label, 0)}" for label in ("lat_month_wind", "lat_wind", "wind", "global"))
    )
    return scores


def evaluate(y_true: pd.Series, scores: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "recall_at_10fpr": recall_at_fpr(y_true, scores, MAX_FPR),
    }


def build_models(
    which: str = "tuned", n_jobs: int | None = None, settings: dict | None = None
) -> dict[str, BaseEstimator]:
    """which is 'tuned' (chosen on 2009-2012) or 'fixed' (the settings from before that search)."""
    if settings is None:
        settings = TUNED_SETTINGS if which == "tuned" else FIXED_SETTINGS
    logistic = settings["logistic_regression"]
    forest = settings["random_forest"]
    boosting = settings["gradient_boosting"]
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=logistic["C"], class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=forest["min_samples_leaf"],
            max_features=forest["max_features"],
            class_weight="balanced",
            random_state=SEED,
            n_jobs=n_jobs,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=boosting["max_iter"],
            learning_rate=boosting["learning_rate"],
            max_leaf_nodes=boosting["max_leaf_nodes"],
            early_stopping=False,
            random_state=SEED,
        ),
    }


def score_all(train: pd.DataFrame, test: pd.DataFrame, which: str = "tuned") -> dict[str, np.ndarray]:
    scores = {"persistence": persistence_scores(test).to_numpy()}
    for name, model in build_models(which).items():
        model.fit(train[FEATURES], train.RI)
        scores[name] = model.predict_proba(test[FEATURES])[:, 1]
    return scores


def grid_for(name: str) -> list[dict]:
    keys = list(SEARCH[name])
    return [dict(zip(keys, values, strict=True)) for values in product(*(SEARCH[name][key] for key in keys))]


def smaller_model(name: str, params: dict) -> tuple:
    """Tie-break toward the fixed setting, then toward a smaller model. Lower sorts first."""
    fixed = FIXED_SETTINGS[name]
    is_fixed = 0 if params == fixed else 1
    if name == "logistic_regression":
        return (is_fixed, abs(params["C"] - fixed["C"]))
    if name == "random_forest":
        feature_rank = {"sqrt": 0, 0.5: 1, 1.0: 2}
        return (is_fixed, -params["min_samples_leaf"], feature_rank[params["max_features"]])
    return (is_fixed, params["learning_rate"], params["max_iter"], params["max_leaf_nodes"])


def search_settings(fit: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    """Score the pre-declared grid on 2009-2012. The test seasons are not an argument."""
    if set(fit.SID) & set(validation.SID):
        raise RuntimeError("a storm is in both the fit window and the validation window")
    rows = []
    for name in SEARCH:
        for params in grid_for(name):
            print(f"validation {name} {params}", flush=True)
            model = build_one(name, params)
            model.fit(fit[FEATURES], fit.RI)
            scores = model.predict_proba(validation[FEATURES])[:, 1]
            rows.append(
                {
                    "model": name,
                    **params,
                    "pr_auc": average_precision_score(validation.RI, scores),
                    "selected": False,
                }
            )
    table = pd.DataFrame(rows)
    chosen = []
    for name in SEARCH:
        part = table[table.model == name].copy()
        best = part.pr_auc.max()
        tied = part[part.pr_auc == best]
        winner_idx = min(tied.index, key=lambda idx: smaller_model(name, params_from_row(name, tied.loc[idx])))
        chosen.append(winner_idx)
    table.loc[chosen, "selected"] = True
    return table


def params_from_row(name: str, row: pd.Series) -> dict:
    return {key: row[key] for key in SEARCH[name]}


def build_one(name: str, params: dict) -> BaseEstimator:
    settings = {key: dict(value) for key, value in FIXED_SETTINGS.items()}
    settings[name] = dict(params)
    # n_jobs=-1 is only for the search. The reported models keep the default, one job.
    return build_models(settings=settings, n_jobs=-1 if name == "random_forest" else None)[name]


def results_table(y_true: pd.Series, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    table = pd.DataFrame([{"model": name, **evaluate(y_true, s)} for name, s in scores.items()])
    table["base_rate"] = y_true.mean()
    return table.round(3)


def plot_pr_curves(y_true: pd.Series, scores: dict[str, np.ndarray], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for (name, s), color in zip(scores.items(), SERIES_COLORS, strict=True):
        precision, recall, _ = precision_recall_curve(y_true, s)
        label = f"{DISPLAY_NAMES[name]}  (PR-AUC {average_precision_score(y_true, s):.3f})"
        ax.plot(recall, precision, drawstyle="steps-post", color=color, linewidth=2, label=label)

    base_rate = y_true.mean()
    ax.axhline(base_rate, color=INK_SECONDARY, linestyle="--", linewidth=1.5)
    ax.annotate(
        f"Base rate {base_rate:.1%} (no-skill floor)",
        xy=(0, base_rate),
        xytext=(6, 6),
        textcoords="offset points",
        ha="left",
        color=INK_SECONDARY,
        fontsize=9,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall (share of RI cases caught)", color=INK_SECONDARY)
    ax.set_ylabel("Precision (share of warnings that were RI)", color=INK_SECONDARY)
    ax.set_title(title, color=INK_PRIMARY, loc="left")
    ax.grid(color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)
    legend = ax.legend(loc="upper right", frameon=False)
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    samples = load_samples()
    train, test = split_by_season(samples)
    describe("train", train)
    describe("test", test)

    # One pass over 2013-2024 after the settings were chosen. Fixed settings are the comparison.
    tuned = score_all(train, test, which="tuned")
    fixed = score_all(train, test, which="fixed")
    climatology = climatology_scores(train, test)
    tuned["climatology"] = climatology
    fixed["climatology"] = climatology

    tuned_table = results_table(test.RI, tuned)
    fixed_table = results_table(test.RI, fixed)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    tuned_table.to_csv(RESULTS_PATH, index=False)
    fixed_table.to_csv(FIXED_RESULTS_PATH, index=False)
    print("tuned")
    print(tuned_table.to_string(index=False))
    print(f"Saved {RESULTS_PATH}")
    print("fixed")
    print(fixed_table.to_string(index=False))
    print(f"Saved {FIXED_RESULTS_PATH}")

    title = f"Precision-recall on test seasons {test.SEASON.min()}-{test.SEASON.max()}"
    plot_pr_curves(test.RI, tuned, title, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


def search_main() -> None:
    """Score the pre-declared grid on 2009-2012. Does not score seasons after 2012."""
    samples = load_samples()
    training = samples[samples.SEASON <= TRAIN_END]
    if (training.groupby("SID").SEASON.nunique() > 1).any():
        raise RuntimeError("a storm spans two seasons, so the season split is not a storm split")
    fit = training[training.SEASON <= FIT_END]
    validation = training[training.SEASON > FIT_END]
    if fit.SEASON.max() != FIT_END or validation.SEASON.max() != TRAIN_END:
        raise RuntimeError("fit/validation windows are not through 2008 and 2009-2012")
    describe("fit", fit)
    describe("validation", validation)

    table = search_settings(fit, validation)
    table["pr_auc"] = table["pr_auc"].round(6)
    TUNING_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(TUNING_PATH, index=False)
    print(table.to_string(index=False))
    print(f"Saved {TUNING_PATH}")
    for _, row in table[table.selected].iterrows():
        print(f"winner {row.model}: {params_from_row(row.model, row)} pr_auc={row.pr_auc}")


if __name__ == "__main__":
    if "--search" in sys.argv:
        search_main()
    else:
        main()
