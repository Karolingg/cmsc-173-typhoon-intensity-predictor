"""Stage 10: the headline models scored on real-time track estimates instead of best tracks.

Reads:  data/samples.csv, data/ibtracs.WP.list.v04r01.csv
Writes: results/realtime.csv, results/realtime_intervals.csv
Downloads JTWC a-decks for 2021-2024 into data/adecks/ (gitignored). A later run reuses them.

Best tracks are reanalysed after each season. A forecaster has the operational estimate made
at the time: the CARQ tau-0 lines in JTWC's a-decks, archived by the NCAR Tropical Cyclone
Guidance Project. That archive has CARQ lines for every named West Pacific storm from 2021
onward (none in 2020), so the comparison uses the 2021-2024 test seasons only.

For each test row, the track features are rebuilt from the estimates issued at that time and
6, 12 and 24 h earlier, each as it was issued then. DIST2LAND and month keep their best-track
values. The label stays the best-track outcome. The models are the headline fit (seasons
through 2012, best tracks), and the same rows are scored both ways. A row whose real-time
wind is 100 kt or more is left out, as 01_prep.py leaves out best-track winds that high.
"""

import importlib.util
import ssl
import urllib.request
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from common import FEATURES, load_samples

RAW_PATH = Path("data/ibtracs.WP.list.v04r01.csv")
ADECK_DIR = Path("data/adecks")
ADECK_URL = "https://hurricanes.ral.ucar.edu/repository/data/adecks_open/{year}/a{atcf}.dat"
RESULTS_PATH = Path("results/realtime.csv")
INTERVALS_PATH = Path("results/realtime_intervals.csv")
FIRST_SEASON = 2021
MODELS = ("persistence", "logistic_regression", "random_forest", "gradient_boosting", "climatology")
MAX_WIND = 100
TRACK_COLUMNS = ("LAT", "LON", "USA_WIND", "dw6", "dw12", "dw24", "dlat6", "dlon6")
WIND_BANDS = ((0, 35, "<35 kt"), (35, 64, "35-63 kt"), (64, 100, "64-99 kt"))


def load_stage(filename: str, name: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def atcf_ids(sids: set[str]) -> pd.DataFrame:
    columns = ["SID", "SEASON", "USA_ATCF_ID"]
    raw = pd.read_csv(RAW_PATH, skiprows=[1], usecols=columns, low_memory=False)
    raw = raw[raw.SID.isin(sids)].dropna(subset=["USA_ATCF_ID"])
    raw = raw[raw.USA_ATCF_ID.str.strip() != ""].drop_duplicates(["SID", "USA_ATCF_ID"])
    return raw.assign(atcf=raw.USA_ATCF_ID.str.strip().str.lower())


def download_adeck(atcf: str) -> Path:
    path = ADECK_DIR / f"a{atcf}.dat"
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = ADECK_URL.format(year=atcf[-4:], atcf=atcf)
    with urllib.request.urlopen(url, timeout=120, context=ssl_context()) as response:
        body = response.read()
    partial = path.with_suffix(".dat.part")
    partial.write_bytes(body)
    partial.replace(path)
    return path


def parse_coordinate(text: str) -> float:
    value = int(text[:-1]) / 10
    return -value if text[-1] in "SW" else value


def carq_estimates(path: Path) -> pd.DataFrame:
    """One tau-0 CARQ estimate per synoptic time: the operational position and wind issued then."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 9 or parts[4] != "CARQ" or parts[5] != "0":
            continue
        if not parts[8].lstrip("-").isdigit() or int(parts[8]) <= 0:
            continue
        rows.append(
            {
                "time": pd.Timestamp(f"{parts[2][:8]} {parts[2][8:10]}:00"),
                "lat": parse_coordinate(parts[6]),
                "lon": parse_coordinate(parts[7]),
                "wind": float(parts[8]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["time", "lat", "lon", "wind"])
    return pd.DataFrame(rows).drop_duplicates("time").set_index("time").sort_index()


def realtime_features(test: pd.DataFrame, estimates: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for index, row in test.iterrows():
        track = estimates.get(row.SID)
        if track is None:
            continue
        time = pd.Timestamp(row.ISO_TIME)
        lags = [time - pd.Timedelta(hours=hours) for hours in (0, 6, 12, 24)]
        if not all(lag in track.index for lag in lags):
            continue
        now, six, twelve, day = (track.loc[lag] for lag in lags)
        rows[index] = {
            "LAT": now.lat,
            "LON": now.lon,
            "USA_WIND": now.wind,
            "dw6": now.wind - six.wind,
            "dw12": now.wind - twelve.wind,
            "dw24": now.wind - day.wind,
            "dlat6": now.lat - six.lat,
            "dlon6": now.lon - six.lon,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def scores_for(
    train: pd.DataFrame, frame: pd.DataFrame, fitted: dict, models_stage: ModuleType
) -> dict:
    scores = {"persistence": frame.dw24.to_numpy()}
    for name, model in fitted.items():
        scores[name] = model.predict_proba(frame[FEATURES])[:, 1]
    scores["climatology"] = models_stage.climatology_scores(train, frame)
    return scores


def metric_rows(
    y: np.ndarray, best: dict, real: dict, frame: pd.DataFrame, models_stage, band: str
) -> list[dict]:
    rows = []
    for name in MODELS:
        for source, scores in (("best_track", best), ("realtime", real)):
            rows.append(
                {
                    "rows": band,
                    "model": name,
                    "track_source": source,
                    **models_stage.evaluate(y, scores[name]),
                    "n_rows": len(y),
                    "n_storms": frame.SID.nunique(),
                    "n_ri": int(y.sum()),
                }
            )
    return rows


def main() -> None:
    models_stage = load_stage("02_models.py", "models_stage")
    intervals_stage = load_stage("05_intervals.py", "intervals_stage")
    samples = load_samples()
    train, test = models_stage.split_by_season(samples)
    test = test[test.SEASON >= FIRST_SEASON]

    ids = atcf_ids(set(test.SID))
    estimates = {}
    for sid, group in ids.groupby("SID"):
        tracks = [carq_estimates(download_adeck(atcf)) for atcf in group.atcf]
        track = pd.concat(tracks).sort_index()
        estimates[sid] = track[~track.index.duplicated()]
    n_estimates = sum(len(track) for track in estimates.values())
    print(
        f"{FIRST_SEASON}-{test.SEASON.max()}: {len(test)} best-track test rows, "
        f"{test.SID.nunique()} storms; {len(ids)} ATCF ids, {n_estimates} CARQ tau-0 estimates"
    )

    real = realtime_features(test, estimates)
    real = real[real.USA_WIND < MAX_WIND]
    matched = test.loc[real.index]
    real_frame = matched.copy()
    for column in TRACK_COLUMNS:
        real_frame[column] = real.loc[matched.index, column]
    print(
        f"matched: {len(matched)} of {len(test)} rows ({matched.SID.nunique()} storms, "
        f"{int(matched.RI.sum())} RI); rows without all four estimates, or with a real-time "
        f"wind of {MAX_WIND} kt or more, are left out"
    )
    wind_gap = (real_frame.USA_WIND - matched.USA_WIND).abs()
    print(
        f"real-time minus best-track wind: mean absolute {wind_gap.mean():.2f} kt, "
        f"differs on {(wind_gap > 0).mean():.1%} of rows; "
        f"dw24 differs on {(real_frame.dw24 != matched.dw24).mean():.1%}"
    )

    fitted = models_stage.build_models()
    for model in fitted.values():
        model.fit(train[FEATURES], train.RI)
    best = scores_for(train, matched, fitted, models_stage)
    real_scores = scores_for(train, real_frame, fitted, models_stage)

    y = matched.RI.to_numpy()
    rows = metric_rows(y, best, real_scores, matched, models_stage, "all")
    for low, high, label in WIND_BANDS:
        band = ((matched.USA_WIND >= low) & (matched.USA_WIND < high)).to_numpy()
        rows += metric_rows(
            y[band],
            {name: value[band] for name, value in best.items()},
            {name: value[band] for name, value in real_scores.items()},
            matched[band],
            models_stage,
            f"best-track wind {label}",
        )
    table = pd.DataFrame(rows)
    for column in ("roc_auc", "pr_auc", "recall_at_10fpr"):
        table[column] = table[column].map(lambda value: f"{value:.3f}")
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    print(table[table.rows == "all"].to_string(index=False))

    sources = (("best_track", best), ("realtime", real_scores))
    paired = {f"{name}_{source}": scores[name] for name in MODELS for source, scores in sources}
    differences = tuple(
        (f"{name}_realtime_minus_best_track", f"{name}_realtime", f"{name}_best_track")
        for name in MODELS
    )
    interval_rows = intervals_stage.interval_rows(
        y,
        paired,
        matched.SID.to_numpy(),
        models_stage.evaluate,
        differences,
        {"rows": "all"},
        {"n_rows": len(y), "n_storms": matched.SID.nunique()},
    )
    intervals_stage.write_table(interval_rows, INTERVALS_PATH)
    intervals_stage.print_differences(interval_rows, "real-time minus best-track, storm bootstrap")
    print(f"Saved {RESULTS_PATH}")
    print(f"Saved {INTERVALS_PATH}")


if __name__ == "__main__":
    main()
