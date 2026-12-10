"""Stage 9: compare track-only models with the same models plus environmental predictors.

Reads:  data/samples_env.csv
Writes: results/env_tuning.csv when called with --search. That run uses seasons through 2012 only.
        After the winners are stored in CHOSEN, a normal run writes the test comparison:
        results/env_results.csv, results/env_onset.csv, results/env_rolling.csv,
        results/env_intervals.csv, results/env_operational.csv, figs/env_pr_curve.png

The grid is the one declared in 02_models.py. Fit is through 2008, validation is 2009-2012,
and 2013-2024 is scored once. Both feature sets are tuned on the same rows.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import GroupKFold

from common import FEATURES, SEED, TRAIN_END, threshold_at_fpr

# Winners on the 2009-2012 validation seasons, stored before any 2013-2024 score.
# The record is results/env_tuning.csv. A normal run does not search again.
# min_samples_leaf, max_iter and max_leaf_nodes are ints. max_features 0.5 is a fraction of the columns.
CHOSEN = {
    "track": {
        "logistic_regression": {"C": 1.0},
        "random_forest": {"min_samples_leaf": 10, "max_features": "sqrt"},
        "gradient_boosting": {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15},
    },
    "track_env": {
        "logistic_regression": {"C": 3.0},
        "random_forest": {"min_samples_leaf": 20, "max_features": 0.5},
        "gradient_boosting": {"learning_rate": 0.05, "max_iter": 100, "max_leaf_nodes": 15},
    },
}

RESULTS_PATH = Path("results/env_results.csv")
TUNING_PATH = Path("results/env_tuning.csv")
ONSET_PATH = Path("results/env_onset.csv")
ROLLING_PATH = Path("results/env_rolling.csv")
INTERVALS_PATH = Path("results/env_intervals.csv")
OPERATIONAL_PATH = Path("results/env_operational.csv")
FIGURE_PATH = Path("figs/env_pr_curve.png")
N_BOOT = 1000
N_SPLITS = 5
FEATURE_SETS = ("track", "track_env")


def load_stage(filename: str, name: str):
    import importlib.util

    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_complete(env_stage) -> pd.DataFrame:
    samples = pd.read_csv(env_stage.OUTPUT_PATH)
    complete = samples.dropna(subset=list(env_stage.ENV_FEATURES)).reset_index(drop=True)
    if complete.empty:
        raise RuntimeError("no rows have all three environmental predictors")
    return complete


def columns_for(feature_set: str, env_stage) -> list[str]:
    if feature_set == "track":
        return list(FEATURES)
    if feature_set == "track_env":
        return [*FEATURES, *env_stage.ENV_FEATURES]
    raise ValueError(feature_set)


def training_windows(samples: pd.DataFrame, models_stage):
    """Fit and validation only. Test seasons are not built here."""
    training = samples[samples.SEASON <= TRAIN_END]
    if (training.groupby("SID").SEASON.nunique() > 1).any():
        raise RuntimeError("a storm spans two seasons")
    fit = training[training.SEASON <= models_stage.FIT_END]
    validation = training[training.SEASON > models_stage.FIT_END]
    if set(fit.SID) & set(validation.SID):
        raise RuntimeError("a storm is in both the fit window and the validation window")
    return fit, validation


def search_feature_set(models_stage, fit, validation, feature_set: str, columns: list[str]) -> pd.DataFrame:
    rows = []
    winners = []
    for name in models_stage.SEARCH:
        scored = []
        for params in models_stage.grid_for(name):
            print(f"validation {feature_set} {name} {params}", flush=True)
            model = models_stage.build_one(name, params)
            model.fit(fit[columns], fit.RI)
            pr_auc = average_precision_score(validation.RI, model.predict_proba(validation[columns])[:, 1])
            scored.append((pr_auc, params))
            rows.append({"feature_set": feature_set, "model": name, **params, "pr_auc": pr_auc, "selected": False})
        best = max(pr_auc for pr_auc, _ in scored)
        tied = [params for pr_auc, params in scored if pr_auc == best]
        winners.append((name, min(tied, key=lambda params: models_stage.smaller_model(name, params))))
    table = pd.DataFrame(rows)
    for name, params in winners:
        match = table.model.eq(name)
        for key, value in params.items():
            match &= table[key].eq(value) | (table[key].isna() & pd.isna(value))
        # eq fails when the cell is NaN for another model's parameter. Compare on this model's keys only.
        picked = pd.Series(True, index=table.index)
        picked &= table.model.eq(name)
        for key, value in params.items():
            picked &= table[key].eq(value)
        if int(picked.sum()) != 1:
            raise RuntimeError(f"could not mark the {feature_set} {name} winner")
        table.loc[picked, "selected"] = True
    return table


def search_main() -> None:
    env_stage = load_stage("08_environment.py", "env_stage")
    models_stage = load_stage("02_models.py", "models_stage")
    samples = load_complete(env_stage)
    fit, validation = training_windows(samples, models_stage)
    print(
        f"fit {len(fit)} rows, {fit.SID.nunique()} storms | "
        f"validation {len(validation)} rows, {validation.SID.nunique()} storms"
    )
    frames = [
        search_feature_set(models_stage, fit, validation, feature_set, columns_for(feature_set, env_stage))
        for feature_set in FEATURE_SETS
    ]
    table = pd.concat(frames, ignore_index=True)
    table["pr_auc"] = table["pr_auc"].round(6)
    TUNING_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(TUNING_PATH, index=False)
    print(table.to_string(index=False))
    print(f"Saved {TUNING_PATH}")
    for _, row in table[table.selected].iterrows():
        params = models_stage.params_from_row(row.model, row)
        print(f"winner {row.feature_set} {row.model}: {params} pr_auc={row.pr_auc}")


def fit_scores(models_stage, train, test, columns: list[str], settings: dict) -> dict[str, np.ndarray]:
    scores = {}
    for name, model in models_stage.build_models(settings=settings).items():
        model.fit(train[columns], train.RI)
        scores[name] = model.predict_proba(test[columns])[:, 1]
    return scores


def metric_frame(models_stage, y_true, scores: dict[str, np.ndarray], feature_set: str) -> pd.DataFrame:
    rows = [{"feature_set": feature_set, "model": name, **models_stage.evaluate(y_true, values)} for name, values in scores.items()]
    table = pd.DataFrame(rows)
    table["base_rate"] = float(np.mean(y_true))
    return table


def onset_frames(errors, models_stage, train, test, feature_set, columns, settings) -> pd.DataFrame:
    train_role = errors.label_onset(train)
    test_role = errors.label_onset(test)
    keep = test_role.isin(["positive", "negative"])
    subset = test.loc[keep]
    y_true = (test_role.loc[keep] == "positive").astype(int).to_numpy()
    scores = {"persistence": subset.dw24.to_numpy()}
    scores.update(fit_scores(models_stage, train, subset, columns, settings))
    onset_train = train.loc[train_role.isin(["positive", "negative"])]
    onset_model = models_stage.build_models(settings=settings)["gradient_boosting"]
    onset_y = (train_role.loc[onset_train.index] == "positive").astype(int)
    onset_model.fit(onset_train[columns], onset_y)
    scores["gradient_boosting_onset"] = onset_model.predict_proba(subset[columns])[:, 1]
    frames = [metric_frame(models_stage, y_true, scores, feature_set).assign(slice="onset")]
    quiet = subset.dw24.to_numpy() < errors.ONSET_WIND_CUT
    quiet_scores = {name: np.asarray(values)[quiet] for name, values in scores.items()}
    frames.append(metric_frame(models_stage, y_true[quiet], quiet_scores, feature_set).assign(slice="onset_under_10kt"))
    return pd.concat(frames, ignore_index=True)


def rolling_frame(models_stage, rolling_stage, samples, feature_set, columns, settings) -> pd.DataFrame:
    rows = []
    for cut in rolling_stage.CUTS:
        block_train, block_test = rolling_stage.split_block(samples, cut)
        if block_train.empty or block_test.empty:
            continue
        model = models_stage.build_models(settings=settings)["gradient_boosting"]
        model.fit(block_train[columns], block_train.RI)
        scores = {
            "gradient_boosting": model.predict_proba(block_test[columns])[:, 1],
            "persistence": block_test.dw24.to_numpy(),
        }
        seasons = f"{cut + 1}-{cut + rolling_stage.BLOCK_SEASONS}"
        for name, values in scores.items():
            metrics = models_stage.evaluate(block_test.RI, values)
            rows.append({
                "feature_set": feature_set,
                "cut": cut,
                "test_seasons": seasons,
                "model": name,
                "n_test": len(block_test),
                **metrics,
                "base_rate": block_test.RI.mean(),
            })
    return pd.DataFrame(rows)


def interval_rows(models_stage, y_true, sid, left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> pd.DataFrame:
    """Storm bootstrap of track_env minus track. Models were already fit; this only resamples scores."""
    rng = np.random.default_rng(SEED)
    storms = np.unique(sid)
    groups = {storm: np.flatnonzero(sid == storm) for storm in storms}
    rows = []
    for name in left:
        draws = []
        for _ in range(N_BOOT):
            chosen = rng.choice(storms, size=len(storms), replace=True)
            index = np.concatenate([groups[storm] for storm in chosen])
            base = models_stage.evaluate(y_true[index], left[name][index])
            other = models_stage.evaluate(y_true[index], right[name][index])
            draws.append({metric: other[metric] - base[metric] for metric in base})
        cloud = pd.DataFrame(draws)
        for metric in cloud.columns:
            point = models_stage.evaluate(y_true, right[name])[metric] - models_stage.evaluate(y_true, left[name])[metric]
            lo = float(np.percentile(cloud[metric], 2.5))
            hi = float(np.percentile(cloud[metric], 97.5))
            rows.append({
                "comparison": f"{name}_track_env_minus_track",
                "metric": metric,
                "point": f"{point:.3f}",
                "lo": f"{lo:.4f}",
                "hi": f"{hi:.4f}",
                "excludes_zero": "yes" if lo > 0 or hi < 0 else "no",
                "n_rows": len(y_true),
                "n_storms": len(storms),
            })
    return pd.DataFrame(rows)


def operational_rows(models_stage, train, test, feature_set, columns, settings) -> pd.DataFrame:
    rows = []
    names = ("persistence", *models_stage.build_models(settings=settings))
    for name in names:
        scores = np.full(len(train), np.nan)
        splitter = GroupKFold(n_splits=N_SPLITS)
        for train_idx, val_idx in splitter.split(train, train.RI, train.SID):
            if name == "persistence":
                scores[val_idx] = train.iloc[val_idx].dw24.to_numpy()
                continue
            model = clone(models_stage.build_models(settings=settings)[name])
            fold = train.iloc[train_idx]
            model.fit(fold[columns], fold.RI)
            scores[val_idx] = model.predict_proba(train.iloc[val_idx][columns])[:, 1]
        if np.isnan(scores).any():
            raise RuntimeError(f"{feature_set} {name}: out-of-fold scores do not cover training")
        threshold = threshold_at_fpr(train.RI.to_numpy(), scores, models_stage.MAX_FPR)
        if name == "persistence":
            test_scores = test.dw24.to_numpy()
        else:
            model = models_stage.build_models(settings=settings)[name]
            model.fit(train[columns], train.RI)
            test_scores = model.predict_proba(test[columns])[:, 1]
        called_train = scores >= threshold
        called_test = test_scores >= threshold
        rows.append({
            "feature_set": feature_set,
            "model": name,
            "threshold": round(float(threshold), 4),
            "test_recall": round(float(called_test[test.RI.to_numpy() == 1].mean()), 3),
            "test_fpr": round(float(called_test[test.RI.to_numpy() == 0].mean()), 3),
            "recall_at_10fpr": round(float(models_stage.evaluate(test.RI, test_scores)["recall_at_10fpr"]), 3),
            "brier": np.nan if name == "persistence" else round(float(brier_score_loss(test.RI, test_scores)), 3),
        })
    return pd.DataFrame(rows)


def plot_boosting(test, scores: dict[str, np.ndarray], path: Path) -> None:
    """Persistence, track-only boosting and boosting with the environmental predictors."""
    colors = {"persistence": "#257de0", "track": "#f2a600", "track_env": "#7c3aed"}
    labels = {
        "persistence": "Persistence (24 h wind change)",
        "track": "Gradient boosting, track only",
        "track_env": "Gradient boosting, track plus environment",
    }
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y_true = test.RI
    for name in ("persistence", "track", "track_env"):
        precision, recall, _ = precision_recall_curve(y_true, scores[name])
        score = average_precision_score(y_true, scores[name])
        ax.plot(recall, precision, color=colors[name], linewidth=2, label=f"{labels[name]}  (PR-AUC {score:.3f})")
    base = float(y_true.mean())
    ax.axhline(base, color="#666666", linestyle="--", linewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Environmental predictors on test seasons {test.SEASON.min()}-{test.SEASON.max()}", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def eval_main() -> None:
    if CHOSEN is None:
        raise SystemExit("The validation search has not been recorded. Run with --search, then store the winners.")
    env_stage = load_stage("08_environment.py", "env_stage")
    models_stage = load_stage("02_models.py", "models_stage")
    errors = load_stage("04_errors.py", "errors_stage")
    rolling_stage = load_stage("03_rolling.py", "rolling_stage")
    samples = load_complete(env_stage)
    train = samples[samples.SEASON <= TRAIN_END]
    test = samples[samples.SEASON > TRAIN_END]
    if set(train.SID) & set(test.SID):
        raise RuntimeError("a storm is in both the training seasons and the test seasons")
    print(
        f"train {len(train)} rows, {train.SID.nunique()} storms | "
        f"test {len(test)} rows, {test.SID.nunique()} storms, RI rate {test.RI.mean():.3f}"
    )

    result_frames = []
    onset = []
    rolling = []
    operational = []
    fitted = {}
    for feature_set in FEATURE_SETS:
        columns = columns_for(feature_set, env_stage)
        settings = CHOSEN[feature_set]
        scores = fit_scores(models_stage, train, test, columns, settings)
        if feature_set == "track":
            scores = {"persistence": test.dw24.to_numpy(), **scores}
            scores["climatology"] = models_stage.climatology_scores(train, test)
        fitted[feature_set] = scores
        result_frames.append(metric_frame(models_stage, test.RI, scores, feature_set))
        onset.append(onset_frames(errors, models_stage, train, test, feature_set, columns, settings))
        rolling.append(rolling_frame(models_stage, rolling_stage, samples, feature_set, columns, settings))
        operational.append(operational_rows(models_stage, train, test, feature_set, columns, settings))

    results = pd.concat(result_frames, ignore_index=True).round(3)
    results.to_csv(RESULTS_PATH, index=False)
    onset_table = pd.concat(onset, ignore_index=True).round(3)
    onset_table.to_csv(ONSET_PATH, index=False)
    rolling_table = pd.concat(rolling, ignore_index=True).round(3)
    rolling_table.to_csv(ROLLING_PATH, index=False)
    operational_table = pd.concat(operational, ignore_index=True)
    operational_table.to_csv(OPERATIONAL_PATH, index=False)
    shared = [name for name in fitted["track"] if name in fitted["track_env"]]
    intervals = interval_rows(
        models_stage, test.RI.to_numpy(), test.SID.to_numpy(),
        {name: fitted["track"][name] for name in shared},
        {name: fitted["track_env"][name] for name in shared},
    )
    intervals.to_csv(INTERVALS_PATH, index=False)
    plot_boosting(test, {
        "persistence": fitted["track"]["persistence"],
        "track": fitted["track"]["gradient_boosting"],
        "track_env": fitted["track_env"]["gradient_boosting"],
    }, FIGURE_PATH)
    print(results.to_string(index=False))
    print(intervals.to_string(index=False))
    print(f"Saved {RESULTS_PATH}")
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    if "--search" in sys.argv:
        search_main()
    else:
        eval_main()
