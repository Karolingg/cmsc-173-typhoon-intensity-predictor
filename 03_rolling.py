"""Stage 3: rolling-origin check of gradient boosting against persistence and climatology.

Reads:  data/samples.csv
Writes: results/rolling.csv, results/rolling_fixed.csv, figs/rolling.png

A single train/test cut (2012 in 02_models.py) could be lucky. Here the cut moves forward in
4-season steps: train on every season up to the cut, test on the next 4 seasons. If gradient
boosting beats persistence in every block, the ranking is not an accident of one split.
Climatology is the training RI rate of the row's latitude, month and wind band.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import FEATURES, load_samples, recall_at_fpr

RESULTS_PATH = Path("results/rolling.csv")
FIXED_RESULTS_PATH = Path("results/rolling_fixed.csv")
FIGURE_PATH = Path("figs/rolling.png")

CUTS = [2000, 2004, 2008, 2012, 2016, 2020]
BLOCK_SEASONS = 4
COLUMNS = [
    "cut", "test_seasons", "model", "n_test", "roc_auc", "pr_auc", "recall_at_10fpr", "base_rate",
]

# Same display names and colours as figs/pr_curve.png, so both figures read as one set.
DISPLAY_NAMES = {
    "gradient_boosting": "Gradient boosting",
    "persistence": "Persistence (24 h wind change)",
    "climatology": "Climatology (latitude, month, wind)",
}
# Same colours as figs/pr_curve.png, including the violet fifth series.
MODEL_COLORS = {
    "gradient_boosting": "#f2a600",
    "persistence": "#257de0",
    "climatology": "#7c3aed",
}
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"


def split_block(samples: pd.DataFrame, cut: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by season, never by shuffled rows: train <= cut, test = the next 4 seasons."""
    train = samples[samples.SEASON <= cut]
    test = samples[(samples.SEASON > cut) & (samples.SEASON <= cut + BLOCK_SEASONS)]
    return train, test


def load_models_stage() -> ModuleType:
    """Load 02_models.py so the boosting settings live in one place (DECISIONS.md 9 and 13).

    importlib is needed because a module name cannot start with a digit.
    """
    path = Path(__file__).with_name("02_models.py")
    spec = importlib.util.spec_from_file_location("models_stage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_block(
    models_stage: ModuleType, train: pd.DataFrame, test: pd.DataFrame, which: str = "tuned"
) -> dict:
    """Return each model's RI scores on the test block (higher score = more likely RI)."""
    model = models_stage.build_models(which)["gradient_boosting"]
    model.fit(train[FEATURES], train.RI)
    return {
        "gradient_boosting": model.predict_proba(test[FEATURES])[:, 1],
        "persistence": test.dw24.to_numpy(),
        "climatology": models_stage.climatology_scores(train, test),
    }


def rolling_table(samples: pd.DataFrame, which: str = "tuned") -> pd.DataFrame:
    """One row per (cut, model): 6 cuts x 3 series = 18 rows."""
    models_stage = load_models_stage()
    rows = []
    for cut in CUTS:
        train, test = split_block(samples, cut)
        test_seasons = f"{cut + 1}-{cut + BLOCK_SEASONS}"
        print(
            f"{which} cut {cut}: train {len(train)} rows (seasons {train.SEASON.min()}-{cut}), "
            f"test {len(test)} rows ({test_seasons}), RI rate {test.RI.mean():.3f}"
        )
        for name, scores in score_block(models_stage, train, test, which).items():
            rows.append(
                {
                    "cut": cut,
                    "test_seasons": test_seasons,
                    "model": name,
                    "n_test": len(test),
                    "roc_auc": roc_auc_score(test.RI, scores),
                    "pr_auc": average_precision_score(test.RI, scores),
                    "recall_at_10fpr": recall_at_fpr(test.RI, scores, models_stage.MAX_FPR),
                    "base_rate": test.RI.mean(),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS).round(3)


def plot_rolling(table: pd.DataFrame, path: Path) -> None:
    """PR-AUC per test block for both models, next to the block's base rate."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    blocks = list(dict.fromkeys(table.test_seasons))
    x = range(len(blocks))

    # Climatology sits near persistence in several blocks, so its labels go below the marker.
    label_offset = {"gradient_boosting": 8, "persistence": 8, "climatology": -14}
    for name in ["gradient_boosting", "persistence", "climatology"]:
        part = table[table.model == name]
        ax.plot(
            x, part.pr_auc, marker="o", linewidth=2, color=MODEL_COLORS[name],
            label=f"{DISPLAY_NAMES[name]} PR-AUC",
        )
        for xi, value in zip(x, part.pr_auc):
            ax.annotate(
                f"{value:.2f}", xy=(xi, value),
                xytext=(0, label_offset[name]), textcoords="offset points",
                ha="center", va="bottom" if label_offset[name] > 0 else "top",
                fontsize=9, color=INK_PRIMARY,
            )

    base = table[table.model == "persistence"].base_rate
    ax.plot(
        x, base, marker="s", linestyle="--", linewidth=1.5, color=INK_SECONDARY,
        label="Block RI base rate (no-skill floor)",
    )
    for xi, value in zip(x, base):
        ax.annotate(
            f"{value:.1%}", xy=(xi, value), xytext=(0, -15), textcoords="offset points",
            ha="center", fontsize=9, color=INK_SECONDARY,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(blocks)
    ax.set_xlim(-0.4, len(blocks) - 0.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Test block (seasons after each cut)", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("PR-AUC", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        "Rolling-origin check: PR-AUC per 4-season test block", color=INK_PRIMARY, loc="left",
        fontsize=13,
    )
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    samples = load_samples()
    tuned = rolling_table(samples, "tuned")
    fixed = rolling_table(samples, "fixed")

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    tuned.to_csv(RESULTS_PATH, index=False)
    fixed.to_csv(FIXED_RESULTS_PATH, index=False)
    print("tuned")
    print(tuned.to_string(index=False))
    print(f"Saved {RESULTS_PATH}")
    print("fixed")
    print(fixed.to_string(index=False))
    print(f"Saved {FIXED_RESULTS_PATH}")

    plot_rolling(tuned, FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
