"""Stage 7: reliability of the model scores, raw and after isotonic calibration.

Reads:  data/samples.csv
Writes: results/calibration.csv, results/calibration_bins.csv, figs/calibration.png

Logistic regression and random forest use balanced class weights, so a score of 0.7 is not a
70% chance of RI. Ranking metrics do not need calibrated scores. This stage checks that, and
fits an isotonic map on 2009-2012 without using the test seasons. The base model stays fit on
seasons through 2008: refitting it through 2012 would change the scores the map was built for.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from common import FEATURES, TRAIN_END, load_samples

METRICS_PATH = Path("results/calibration.csv")
BINS_PATH = Path("results/calibration_bins.csv")
FIGURE_PATH = Path("figs/calibration.png")
FIT_END = 2008
N_BINS = 10
MODELS = ("logistic_regression", "random_forest", "gradient_boosting")
# Bins with a handful of test rows swing the curve (isotonic leaves a few scores in their own bin).
MIN_PLOT_N = 20
LABEL_OFFSET = {
    "logistic_regression": (0, 8),
    "random_forest": (0, -12),
    "gradient_boosting": (11, 3),
}


def load_stage(filename: str, name: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def season_slices(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2009-2012 is held out of the fit so the isotonic map is not fit on rows the model memorised."""
    fit = train[train.SEASON <= FIT_END]
    calibrate = train[train.SEASON > FIT_END]
    return fit, calibrate


def positive_scores(model, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[FEATURES])[:, 1]


def reliability_rows(y_true: np.ndarray, scores: np.ndarray) -> list[dict]:
    edges = np.linspace(0, 1, N_BINS + 1)
    bin_id = np.clip(np.digitize(scores, edges[1:-1]), 0, N_BINS - 1)
    rows = []
    for i in range(N_BINS):
        chosen = bin_id == i
        count = int(chosen.sum())
        rows.append(
            {
                "bin": i,
                "lo": edges[i],
                "hi": edges[i + 1],
                "n": count,
                "mean_predicted": float(scores[chosen].mean()) if count else np.nan,
                "observed_rate": float(y_true[chosen].mean()) if count else np.nan,
            }
        )
    return rows


def metric_row(name: str, kind: str, y_true: np.ndarray, scores: np.ndarray, evaluate) -> dict:
    metrics = evaluate(y_true, scores)
    return {
        "model": name,
        "scores": kind,
        **metrics,
        "brier": brier_score_loss(y_true, scores),
    }


def plot_reliability(bin_table: pd.DataFrame, metric_table: pd.DataFrame, models_stage: ModuleType) -> None:
    # SERIES_COLORS is persistence, then the three models, then climatology.
    colors = dict(zip(MODELS, models_stage.SERIES_COLORS[1:4], strict=True))
    panels = (
        ("reported_raw", "Raw scores (fit on seasons through 2012)"),
        ("holdout_calibrated", "Isotonic scores (fit through 2008, map fit on 2009-2012)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    for ax, (kind, title) in zip(axes, panels, strict=True):
        ax.plot([0, 1], [0, 1], color=models_stage.INK_SECONDARY, linestyle="--", linewidth=1.5)
        for name in MODELS:
            part = bin_table[(bin_table.model == name) & (bin_table.scores == kind) & (bin_table.n >= MIN_PLOT_N)]
            brier = float(metric_table[(metric_table.model == name) & (metric_table.scores == kind)].brier.iloc[0])
            label = f"{models_stage.DISPLAY_NAMES[name]}  (Brier {brier:.3f})"
            ax.plot(
                part.mean_predicted, part.observed_rate, marker="o", color=colors[name],
                linewidth=2, label=label,
            )
            for _, row in part.iterrows():
                ax.annotate(
                    str(int(row.n)),
                    xy=(row.mean_predicted, row.observed_rate),
                    xytext=LABEL_OFFSET[name],
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=colors[name],
                )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability in the bin", color=models_stage.INK_SECONDARY)
        ax.set_title(title, color=models_stage.INK_PRIMARY, loc="left", fontsize=11)
        ax.grid(color=models_stage.GRIDLINE, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=models_stage.INK_SECONDARY)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(models_stage.AXIS_LINE)
        legend = ax.legend(loc="upper left", frameon=False, fontsize=8)
        for text in legend.get_texts():
            text.set_color(models_stage.INK_PRIMARY)
    axes[0].set_ylabel("Observed RI rate", color=models_stage.INK_SECONDARY)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    plt.close(fig)


def write_rounded(table: pd.DataFrame, path: Path, float_columns: tuple[str, ...]) -> None:
    out = table.copy()
    for column in float_columns:
        out[column] = table[column].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)


def main() -> None:
    models_stage = load_stage("02_models.py", "models_stage")
    samples = load_samples()
    train, test = models_stage.split_by_season(samples)
    fit, calibrate = season_slices(train)
    if set(fit.SID) & set(calibrate.SID) or set(train.SID) & set(test.SID):
        raise RuntimeError("a storm crosses the fit, calibration, or test window")
    print(
        f"fit through {FIT_END}: {len(fit)} rows | calibrate {FIT_END + 1}-{TRAIN_END}: "
        f"{len(calibrate)} rows | test: {len(test)} rows"
    )

    reported = models_stage.score_all(train, test)
    headline = pd.read_csv(models_stage.RESULTS_PATH).set_index("model")
    y_test = test.RI.to_numpy()
    metric_rows = []
    bin_rows = []
    for name in MODELS:
        raw = np.asarray(reported[name], dtype=float)
        reported_metrics = metric_row(name, "reported_raw", y_test, raw, models_stage.evaluate)
        for metric in ("roc_auc", "pr_auc", "recall_at_10fpr"):
            got = float(pd.Series([reported_metrics[metric]]).round(3).iloc[0])
            expected = float(headline.loc[name, metric])
            if got != expected:
                raise SystemExit(f"{name} {metric} is {got:.3f}, but results.csv has {expected:.3f}")
        metric_rows.append(reported_metrics)
        for row in reliability_rows(y_test, raw):
            bin_rows.append({"model": name, "scores": "reported_raw", **row})

        model = models_stage.build_models()[name]
        model.fit(fit[FEATURES], fit.RI)
        cal_scores = positive_scores(model, calibrate)
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        isotonic.fit(cal_scores, calibrate.RI.to_numpy())
        holdout_raw = positive_scores(model, test)
        holdout_calibrated = isotonic.predict(holdout_raw)
        for kind, scores in (("holdout_raw", holdout_raw), ("holdout_calibrated", holdout_calibrated)):
            metric_rows.append(metric_row(name, kind, y_test, scores, models_stage.evaluate))
            for row in reliability_rows(y_test, scores):
                bin_rows.append({"model": name, "scores": kind, **row})
        raw_metrics = metric_rows[-2]
        cal_metrics = metric_rows[-1]
        shifts = [
            f"{metric} {cal_metrics[metric] - raw_metrics[metric]:+.3f}"
            for metric in ("roc_auc", "pr_auc", "recall_at_10fpr")
        ]
        print(f"{name}: calibration shifts holdout ranking by {', '.join(shifts)}; Brier {raw_metrics['brier']:.3f} -> {cal_metrics['brier']:.3f}")

    metrics = pd.DataFrame(metric_rows)
    train_rate = float(train.RI.mean())
    reference = brier_score_loss(y_test, np.full(len(y_test), train_rate))
    metrics["brier_skill"] = 1 - metrics.brier / reference
    print(
        f"Brier skill reference: the training RI rate {train_rate:.4f} on every test row, "
        f"Brier {reference:.4f}"
    )
    bins = pd.DataFrame(bin_rows)
    metric_columns = ("roc_auc", "pr_auc", "recall_at_10fpr", "brier", "brier_skill")
    write_rounded(metrics, METRICS_PATH, metric_columns)
    write_rounded(bins, BINS_PATH, ("lo", "hi", "mean_predicted", "observed_rate"))
    plot_reliability(bins, metrics, models_stage)
    print(f"Saved {METRICS_PATH}")
    print(f"Saved {BINS_PATH}")
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
