"""Stage 4: error analysis of gradient boosting on the test seasons.

Reads:  data/samples.csv
Prints: the numbers behind docs/error_analysis.md
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_curve

from common import FEATURES, SEED, load_samples

COMPARED_MODELS = ("gradient_boosting", "random_forest")
REPEATS = 10

BREAKDOWNS = [
    ("USA_WIND", [0, 35, 64, 100], ["<35 kt", "35-63 kt", "64-99 kt"]),
    ("dw24", [-200, 1, 10, 20, 200], ["<=0 (steady/weakening)", "1-9", "10-19", ">=20"]),
    ("DIST2LAND", [0, 200, 500, 100000], ["<200 km", "200-499 km", ">=500 km"]),
    ("month", [1, 6, 9, 11, 13], ["Jan-May", "Jun-Aug", "Sep-Oct", "Nov-Dec"]),
    ("LAT", [-90, 10, 20, 30, 90], ["<10N", "10-20N", "20-30N", ">=30N"]),
]
FEATURE_GROUPS = {
    "wind change (dw6, dw12, dw24)": ["dw6", "dw12", "dw24"],
    "position (LAT, LON)": ["LAT", "LON"],
}
# A past gain of 10 kt is the error-analysis line between "not started" and "already rising".
ONSET_WIND_CUT = 10


def load_models_stage() -> ModuleType:
    path = Path(__file__).with_name("02_models.py")
    spec = importlib.util.spec_from_file_location("models_stage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def threshold_at_fpr(
    y_true: pd.Series, scores: pd.Series, max_fpr: float
) -> tuple[float, float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    allowed = np.where(fpr <= max_fpr)[0]
    best = allowed[np.argmax(tpr[allowed])]
    return thresholds[best], fpr[best], tpr[best]


def add_next_24h_change(test: pd.DataFrame) -> pd.DataFrame:
    later = test[["SID", "ISO_TIME", "USA_WIND"]].rename(columns={"USA_WIND": "wind_24h"})
    later["ISO_TIME"] -= pd.Timedelta(hours=24)
    test = test.merge(later, on=["SID", "ISO_TIME"], how="left")
    test["dwind_next24"] = test.wind_24h - test.USA_WIND
    return test


def print_summary(test: pd.DataFrame, threshold: float, fpr: float, tpr: float) -> None:
    ri = test[test.RI == 1]
    print(
        f"## Gradient boosting at 10% FPR: threshold {threshold:.3f}, "
        f"FPR {fpr:.3f}, recall {tpr:.3f}"
    )
    print(f"RI cases {len(ri)}, caught {int(ri.warned.sum())}, missed {int((~ri.warned).sum())}")
    print(
        f"Warnings {int(test.warned.sum())}, "
        f"of which RI {int((test.warned & (test.RI == 1)).sum())} "
        f"(precision {test[test.warned].RI.mean():.3f})"
    )


def print_recall_by(test: pd.DataFrame, column: str, bins: list[int], labels: list[str]) -> None:
    bucket = pd.cut(test[column], bins=bins, labels=labels, right=False)
    ri = test.RI == 1
    table = pd.DataFrame({
        "RI cases": ri.groupby(bucket, observed=False).sum(),
        "recall": test[ri].warned.groupby(bucket[ri], observed=False).mean().round(3),
        "RI rate": test.RI.groupby(bucket, observed=False).mean().round(3),
    })
    table.index.name = "bucket"
    print(f"\n### Recall by {column}\n{table.to_string()}")


def print_caught_vs_missed(test: pd.DataFrame) -> None:
    ri = test[test.RI == 1]
    medians = pd.DataFrame({
        "caught": ri[ri.warned][FEATURES].median(),
        "missed": ri[~ri.warned][FEATURES].median(),
    })
    print(f"\n### Median features: caught vs missed RI cases\n{medians.round(1).to_string()}")


def print_storm_level(test: pd.DataFrame) -> None:
    ri = test[test.RI == 1]
    storm_hit = ri.groupby("SID").warned.any()
    first_ri = ri.sort_values("ISO_TIME").groupby("SID").first()
    print(
        f"\n### Storm level\nTest storms {test.SID.nunique()}, "
        f"with at least one RI row {len(storm_hit)}"
    )
    print(
        f"RI storms with at least one warning during an RI row: "
        f"{int(storm_hit.sum())} ({storm_hit.mean():.1%})"
    )
    print(
        f"First RI row of each storm warned: {first_ri.warned.mean():.1%} "
        f"(vs {ri.warned.mean():.1%} of all RI rows)"
    )


def print_false_alarms(test: pd.DataFrame) -> None:
    false_alarms = test[test.warned & (test.RI == 0)]
    change = false_alarms.dwind_next24.dropna()
    print(f"\n### False alarms ({len(false_alarms)})")
    print(f"Actual 24 h change known for {len(change) / len(false_alarms):.1%}")
    print(
        f"Of those, near misses (+20 to +29 kt): {change.between(20, 29).mean():.1%}; "
        f"intensified at all (>0 kt): {(change > 0).mean():.1%}; "
        f"weakened (<0 kt): {(change < 0).mean():.1%}"
    )


def grouped_importance(model: BaseEstimator, test: pd.DataFrame, columns: list[str]) -> float:
    rng = np.random.default_rng(SEED)
    baseline = average_precision_score(test.RI, model.predict_proba(test[FEATURES])[:, 1])
    drops = []
    for _ in range(REPEATS):
        shuffled = test[FEATURES].copy()
        shuffled[columns] = shuffled[columns].to_numpy()[rng.permutation(len(shuffled))]
        shuffled_scores = model.predict_proba(shuffled)[:, 1]
        drops.append(baseline - average_precision_score(test.RI, shuffled_scores))
    return float(np.mean(drops))


def label_onset(frame: pd.DataFrame) -> pd.Series:
    """Mark the onset task. An episode is a run of RI rows with no non-RI sample between them.

    Positive: the first row of an episode. Negative: not in an episode, and the past 24 h
    gain is under ONSET_WIND_CUT. Every other row is excluded, including the rest of an episode
    and rows that have already gained 10 kt without yet being RI.
    """
    ordered = frame.sort_values(["SID", "ISO_TIME"], kind="mergesort")
    is_ri = ordered.RI.eq(1)
    previous_was_ri = is_ri.groupby(ordered.SID, sort=False).shift(fill_value=False).astype(bool)
    role = pd.Series("excluded", index=ordered.index, dtype=object)
    role.loc[is_ri & ~previous_was_ri] = "positive"
    role.loc[~is_ri & (ordered.dw24 < ONSET_WIND_CUT)] = "negative"
    return role.reindex(frame.index)


def print_onset(train: pd.DataFrame, test: pd.DataFrame, models_stage: ModuleType) -> None:
    """Score the fitted models on onset rows only, then a boosting model trained on that label."""
    train_role = label_onset(train)
    test_role = label_onset(test)
    keep = test_role.isin(["positive", "negative"])
    subset = test.loc[keep]
    y_true = (test_role.loc[keep] == "positive").astype(int)
    n_positive = int(y_true.sum())
    n_negative = int((y_true == 0).sum())
    print("\n### Onset-only evaluation")
    print(
        "Positives are the first RI row of each episode. Negatives are rows outside an episode "
        f"with dw24 < {ONSET_WIND_CUT} kt. Other rows are excluded."
    )
    print(
        f"Test subset: {len(subset)} rows, {n_positive} onsets, {n_negative} negatives, "
        f"base rate {y_true.mean():.3f}. Excluded test rows: {int((test_role == 'excluded').sum())}."
    )

    scores = {
        "persistence": subset.dw24.to_numpy(),
        "random_forest": subset.score_random_forest.to_numpy(),
        "gradient_boosting": subset.score_gradient_boosting.to_numpy(),
    }
    logistic = models_stage.build_models()["logistic_regression"]
    logistic.fit(train[FEATURES], train.RI)
    scores["logistic_regression"] = logistic.predict_proba(subset[FEATURES])[:, 1]

    onset_train = train.loc[train_role.isin(["positive", "negative"])]
    onset_model = models_stage.build_models()["gradient_boosting"]
    onset_model.fit(onset_train[FEATURES], (train_role.loc[onset_train.index] == "positive").astype(int))
    scores["gradient_boosting_onset"] = onset_model.predict_proba(subset[FEATURES])[:, 1]

    order = (
        "persistence", "logistic_regression", "random_forest",
        "gradient_boosting", "gradient_boosting_onset",
    )
    print(metrics_table(order, y_true, scores, models_stage))

    # Negatives are all below the cut, so an onset that has already gained 10 kt outranks every
    # negative on dw24. The rows still under the cut are the ones that have not started rising.
    quiet = subset.dw24.to_numpy() < ONSET_WIND_CUT
    quiet_y = y_true.to_numpy()[quiet]
    quiet_scores = {name: np.asarray(value)[quiet] for name, value in scores.items()}
    n_quiet_onsets = int(quiet_y.sum())
    print(
        f"Onsets with dw24 >= {ONSET_WIND_CUT} kt: {n_positive - n_quiet_onsets} of {n_positive}. "
        f"Under the cut: {n_quiet_onsets} onsets, base rate {quiet_y.mean():.3f}."
    )
    print(metrics_table(order, quiet_y, quiet_scores, models_stage))


def metrics_table(order, y_true, scores, models_stage: ModuleType) -> str:
    rows = []
    base_rate = float(np.mean(y_true))
    for name in order:
        metrics = models_stage.evaluate(y_true, scores[name])
        rows.append({"model": name, **metrics, "base_rate": base_rate})
    return pd.DataFrame(rows).round(3).to_string(index=False)


def print_importance(models: dict[str, BaseEstimator], test: pd.DataFrame) -> None:
    print(f"\n### Permutation importance on the test seasons (drop in PR-AUC, {REPEATS} repeats)")
    for name in COMPARED_MODELS:
        result = permutation_importance(
            models[name], test[FEATURES], test.RI, scoring="average_precision",
            n_repeats=REPEATS, random_state=SEED, n_jobs=-1,
        )
        ranked = pd.Series(result.importances_mean, index=FEATURES)
        ranked = ranked.sort_values(ascending=False).round(3)
        print(f"{name}: " + ", ".join(f"{feature} {value}" for feature, value in ranked.items()))

    print(f"\n### Grouped permutation importance (features shuffled together, {REPEATS} repeats)")
    for name in COMPARED_MODELS:
        drops = [
            f"{label} {grouped_importance(models[name], test, cols):.3f}"
            for label, cols in FEATURE_GROUPS.items()
        ]
        print(f"{name}: " + ", ".join(drops))


def main() -> None:
    models_stage = load_models_stage()
    samples = load_samples()
    samples["ISO_TIME"] = pd.to_datetime(samples["ISO_TIME"])
    train, test = models_stage.split_by_season(samples)
    test = test.copy()

    all_models = models_stage.build_models()
    models = {name: all_models[name] for name in COMPARED_MODELS}
    thresholds = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.RI)
        test[f"score_{name}"] = model.predict_proba(test[FEATURES])[:, 1]
        thresholds[name] = threshold_at_fpr(test.RI, test[f"score_{name}"], models_stage.MAX_FPR)

    threshold, fpr, tpr = thresholds["gradient_boosting"]
    test["warned"] = test.score_gradient_boosting >= threshold
    test = add_next_24h_change(test)

    print_summary(test, threshold, fpr, tpr)
    for column, bins, labels in BREAKDOWNS:
        print_recall_by(test, column, bins, labels)
    print_caught_vs_missed(test)
    print_storm_level(test)
    print_false_alarms(test)

    forest_warned = test.score_random_forest >= thresholds["random_forest"][0]
    agreement = (test.warned == forest_warned).mean()
    correlation = np.corrcoef(test.score_gradient_boosting, test.score_random_forest)[0, 1]
    print(
        f"\n### Forest vs boosting warnings agree on {agreement:.1%} of test rows; "
        f"score correlation {correlation:.3f}"
    )

    print_importance(models, test)
    print_onset(train, test, models_stage)


if __name__ == "__main__":
    main()
