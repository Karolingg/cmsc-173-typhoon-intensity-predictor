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

RESULTS_PATH = Path("results/results.csv")
FIGURE_PATH = Path("figs/pr_curve.png")
MAX_FPR = 0.10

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


def build_models() -> dict[str, BaseEstimator]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, early_stopping=False, random_state=SEED
        ),
    }


def score_all(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    scores = {"persistence": persistence_scores(test).to_numpy()}
    for name, model in build_models().items():
        model.fit(train[FEATURES], train.RI)
        scores[name] = model.predict_proba(test[FEATURES])[:, 1]
    return scores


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

    scores = score_all(train, test)
    scores["climatology"] = climatology_scores(train, test)

    table = results_table(test.RI, scores)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    print(table.to_string(index=False))
    print(f"Saved {RESULTS_PATH}")

    title = f"Precision-recall on test seasons {test.SEASON.min()}-{test.SEASON.max()}"
    plot_pr_curves(test.RI, scores, title, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
