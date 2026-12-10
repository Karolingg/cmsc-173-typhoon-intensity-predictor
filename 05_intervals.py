"""Stage 5: storm-level bootstrap intervals for the headline comparison and the rolling check.

Reads:  data/samples.csv
Writes: results/intervals.csv, results/rolling_intervals.csv

Models are fit once. Only test storms are redrawn: rows of one storm are 6 h apart and their
24 h label windows overlap, so a row-level bootstrap would report intervals that are too narrow.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from common import SEED, load_samples

INTERVALS_PATH = Path("results/intervals.csv")
ROLLING_INTERVALS_PATH = Path("results/rolling_intervals.csv")
N_BOOT = 1000
PERCENTILES = (2.5, 97.5)
METRICS = ("roc_auc", "pr_auc", "recall_at_10fpr")

# Paired gaps use one storm draw for both scores, so the interval is for the difference.
TEST_DIFFERENCES = (
    ("logistic_regression_minus_persistence", "logistic_regression", "persistence"),
    ("random_forest_minus_persistence", "random_forest", "persistence"),
    ("gradient_boosting_minus_persistence", "gradient_boosting", "persistence"),
    ("random_forest_minus_gradient_boosting", "random_forest", "gradient_boosting"),
)
ROLLING_DIFFERENCES = (
    ("gradient_boosting_minus_persistence", "gradient_boosting", "persistence"),
)


def load_stage(filename: str, name: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def storm_groups(sids: np.ndarray) -> list[np.ndarray]:
    """Row indices of each storm, in sorted SID order so the draw does not depend on row order."""
    order = np.argsort(sids, kind="mergesort")
    sorted_sids = sids[order]
    if len(sorted_sids) == 0:
        return []
    change = np.flatnonzero(sorted_sids[1:] != sorted_sids[:-1]) + 1
    splits = np.concatenate(([0], change, [len(sorted_sids)]))
    return [order[splits[i] : splits[i + 1]] for i in range(len(splits) - 1)]


def resample_indices(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    drawn = rng.integers(0, len(groups), size=len(groups))
    return np.concatenate([groups[i] for i in drawn])


def bootstrap_metrics(
    y: np.ndarray, scores: dict[str, np.ndarray], sids: np.ndarray, evaluate
) -> dict[str, dict[str, np.ndarray]]:
    groups = storm_groups(sids)
    rng = np.random.default_rng(SEED)
    store = {name: {metric: np.empty(N_BOOT) for metric in METRICS} for name in scores}
    for draw in range(N_BOOT):
        idx = resample_indices(groups, rng)
        y_draw = y[idx]
        if y_draw.min() == y_draw.max():
            raise RuntimeError(f"Bootstrap draw {draw} has a single class")
        for name, score in scores.items():
            values = evaluate(y_draw, score[idx])
            for metric in METRICS:
                store[name][metric][draw] = values[metric]
    return store


def excludes_zero(lo: float, hi: float) -> str:
    return "yes" if lo > 0 or hi < 0 else "no"


def interval_rows(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    sids: np.ndarray,
    evaluate,
    differences: tuple[tuple[str, str, str], ...],
    prefix: dict,
    suffix: dict,
) -> list[dict]:
    points = {name: evaluate(y, score) for name, score in scores.items()}
    store = bootstrap_metrics(y, scores, sids, evaluate)
    rows = []
    for name in scores:
        for metric in METRICS:
            lo, hi = np.percentile(store[name][metric], PERCENTILES)
            rows.append(_interval_row(prefix, name, metric, points[name][metric], lo, hi, "", suffix))
    for label, left, right in differences:
        for metric in METRICS:
            diff = store[left][metric] - store[right][metric]
            lo, hi = np.percentile(diff, PERCENTILES)
            point = points[left][metric] - points[right][metric]
            rows.append(_interval_row(prefix, label, metric, point, lo, hi, excludes_zero(lo, hi), suffix))
    return rows


def _interval_row(prefix, comparison, metric, point, lo, hi, gap_excludes_zero, suffix) -> dict:
    return {
        **prefix,
        "comparison": comparison,
        "metric": metric,
        "point": point,
        "lo": lo,
        "hi": hi,
        "excludes_zero": gap_excludes_zero,
        **suffix,
    }


def check_matches_headline(points: dict[str, dict[str, float]], headline_path: Path) -> None:
    """The full-sample scores are the committed ones. Intervals must not replace them."""
    headline = pd.read_csv(headline_path).set_index("model")
    for name, metrics in points.items():
        if name not in headline.index:
            continue
        for metric in METRICS:
            got = float(pd.Series([metrics[metric]]).round(3).iloc[0])
            expected = float(headline.loc[name, metric])
            if got != expected:
                raise SystemExit(
                    f"{name} {metric} is {got:.3f}, but {headline_path} has {expected:.3f}"
                )


def write_table(rows: list[dict], path: Path) -> None:
    """Write points at 3 decimals, like results.csv. Bounds keep 4, so a bound that rounds to 0.000 still shows its sign."""
    table = pd.DataFrame(rows)
    out = table.copy()
    out["point"] = table["point"].map(lambda value: f"{value:.3f}")
    out["lo"] = table["lo"].map(lambda value: f"{value:.4f}")
    out["hi"] = table["hi"].map(lambda value: f"{value:.4f}")
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)


def print_differences(rows: list[dict], title: str) -> None:
    print(f"\n{title}")
    for row in rows:
        if row["excludes_zero"] == "":
            continue
        print(
            f"  {row['comparison']} {row['metric']}: {row['point']:.3f} "
            f"[{row['lo']:.4f}, {row['hi']:.4f}] excludes zero: {row['excludes_zero']}"
        )


def main() -> None:
    models_stage = load_stage("02_models.py", "models_stage")
    rolling_stage = load_stage("03_rolling.py", "rolling_stage")
    samples = load_samples()
    train, test = models_stage.split_by_season(samples)
    print(
        f"train: {len(train)} rows, {train.SID.nunique()} storms | "
        f"test: {len(test)} rows, {test.SID.nunique()} storms"
    )

    print("Fitting the comparison models once, then resampling test storms.")
    scores = {
        name: np.asarray(score, dtype=float)
        for name, score in models_stage.score_all(train, test).items()
    }
    y = test.RI.to_numpy()
    check_matches_headline(
        {name: models_stage.evaluate(y, score) for name, score in scores.items()},
        models_stage.RESULTS_PATH,
    )
    test_rows = interval_rows(
        y,
        scores,
        test.SID.to_numpy(),
        models_stage.evaluate,
        TEST_DIFFERENCES,
        {},
        {"n_rows": len(test), "n_storms": int(test.SID.nunique())},
    )
    write_table(test_rows, INTERVALS_PATH)
    print_differences(test_rows, "Test seasons, 95% storm-bootstrap intervals")
    print(f"Saved {INTERVALS_PATH}")

    rolling_rows = []
    for cut in rolling_stage.CUTS:
        block_train, block_test = rolling_stage.split_block(samples, cut)
        print(f"cut {cut}: fitting on seasons through {cut}")
        block_scores = {
            name: np.asarray(score, dtype=float)
            for name, score in rolling_stage.score_block(models_stage, block_train, block_test).items()
            if name in ("gradient_boosting", "persistence")
        }
        seasons = f"{cut + 1}-{cut + rolling_stage.BLOCK_SEASONS}"
        print(
            f"cut {cut} ({seasons}): train {len(block_train)} rows, {block_train.SID.nunique()} storms | "
            f"test {len(block_test)} rows, {block_test.SID.nunique()} storms"
        )
        rolling_rows.extend(
            interval_rows(
                block_test.RI.to_numpy(),
                block_scores,
                block_test.SID.to_numpy(),
                models_stage.evaluate,
                ROLLING_DIFFERENCES,
                {"cut": cut, "test_seasons": seasons},
                {
                    "n_train_rows": len(block_train),
                    "n_train_storms": int(block_train.SID.nunique()),
                    "n_rows": len(block_test),
                    "n_storms": int(block_test.SID.nunique()),
                },
            )
        )
    write_table(rolling_rows, ROLLING_INTERVALS_PATH)
    print_differences(rolling_rows, "Rolling blocks, boosting minus persistence")
    print(f"Saved {ROLLING_INTERVALS_PATH}")


if __name__ == "__main__":
    main()
