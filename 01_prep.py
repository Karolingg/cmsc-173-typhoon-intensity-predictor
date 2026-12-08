"""Stage 1: build the labelled sample table from IBTrACS West Pacific best-track data.

Reads:  data/ibtracs.WP.list.v04r01.csv (downloaded from NOAA NCEI if missing)
Writes: data/samples.csv

Source: https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv
"""

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "ibtracs.WP.list.v04r01.csv"
SAMPLES_PATH = DATA_DIR / "samples.csv"
RAW_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-"
    "climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv"
)

RAW_COLUMNS = ["SID", "SEASON", "ISO_TIME", "LAT", "LON", "USA_WIND", "DIST2LAND", "TRACK_TYPE"]

SYNOPTIC_HOURS = (0, 6, 12, 18)  # keep a regular 6 h step, so 4 rows = 24 h
STEPS_24H = 4
LABEL_GAP = pd.Timedelta(hours=24)
RI_THRESHOLD = 30  # kt gained in 24 h
WIND_CEILING = 100  # kt; stronger storms are dropped (DECISIONS.md 4)
ISO_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Output contract shared with common.FEATURES and 02_models.py / 03_rolling.py.
FEATURE_COLUMNS = [
    "LAT", "LON", "USA_WIND", "DIST2LAND",
    "dw6", "dw12", "dw24", "dlat6", "dlon6", "month",
]
OUTPUT_COLUMNS = ["SID", "SEASON", "ISO_TIME", *FEATURE_COLUMNS, "RI"]


def download_raw(path: Path = RAW_PATH) -> Path:
    """Fetch the raw IBTrACS CSV once and reuse the local copy afterwards."""
    if path.exists():
        print(f"Using existing {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {RAW_URL} -> {path} (about 115 MB)")
    urlretrieve(RAW_URL, path)
    return path


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read the raw IBTrACS CSV. Row 2 of the file holds the units, so skip it."""
    raw = pd.read_csv(
        path,
        usecols=RAW_COLUMNS,
        skiprows=[1],  # units row: Year, degrees_north, kts, mb, ...
        parse_dates=["ISO_TIME"],
        low_memory=False,
    )
    # Missing JTWC wind is written as a blank field, which reads as a string.
    raw["USA_WIND"] = pd.to_numeric(raw["USA_WIND"], errors="coerce")
    return raw


def build_samples(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter to main-track 6-hourly rows, then add past-only features and the RI label."""
    df = raw.loc[
        raw["TRACK_TYPE"].eq("main")
        & raw["ISO_TIME"].dt.hour.isin(SYNOPTIC_HOURS)
        & raw["ISO_TIME"].dt.minute.eq(0)
    ].dropna(subset=["USA_WIND"])
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    # Per-storm shifts so no row sees another storm (DECISIONS.md 5).
    # Features use the past only: 1, 2 and 4 rows back are 6, 12 and 24 h.
    by_storm = df.groupby("SID")
    dw6 = df["USA_WIND"] - by_storm["USA_WIND"].shift(1)
    dw12 = df["USA_WIND"] - by_storm["USA_WIND"].shift(2)
    dw24 = df["USA_WIND"] - by_storm["USA_WIND"].shift(STEPS_24H)
    dlat6 = df["LAT"] - by_storm["LAT"].shift(1)
    dlon6 = df["LON"] - by_storm["LON"].shift(1)
    # Only the label looks ahead: the same storm 4 rows later.
    wind_ahead = by_storm["USA_WIND"].shift(-STEPS_24H)
    time_ahead = by_storm["ISO_TIME"].shift(-STEPS_24H)

    # A storm's record can skip times, so demand a gap of exactly 24 h (DECISIONS.md 3).
    exact_gap = (time_ahead - df["ISO_TIME"]).eq(LABEL_GAP) & wind_ahead.notna()
    print(f"Dropped {int((~exact_gap).sum()):,} rows without a record exactly 24 h ahead")

    keep = exact_gap & df["USA_WIND"].lt(WIND_CEILING)
    samples = df.loc[keep].copy()
    samples["dw6"] = dw6.loc[keep]
    samples["dw12"] = dw12.loc[keep]
    samples["dw24"] = dw24.loc[keep]
    samples["dlat6"] = dlat6.loc[keep]
    samples["dlon6"] = dlon6.loc[keep]
    samples["month"] = samples["ISO_TIME"].dt.month
    samples["RI"] = (wind_ahead.loc[keep] - samples["USA_WIND"]).ge(RI_THRESHOLD).astype(int)

    # The first rows of every storm have no past window yet.
    samples = samples.dropna(subset=["dw6", "dw12", "dw24", "dlat6", "dlon6"])

    # LAT and LON come in multiples of 0.1 deg, so the 6 h offsets are too;
    # rounding drops the binary float noise that subtraction leaves behind.
    samples[["dlat6", "dlon6"]] = samples[["dlat6", "dlon6"]].round(1)

    # Wind columns are whole knots; keep the saved table readable.
    for column in ["USA_WIND", "dw6", "dw12", "dw24"]:
        samples[column] = samples[column].astype(int)

    samples = samples.sort_values(["SEASON", "SID", "ISO_TIME"]).reset_index(drop=True)
    samples["ISO_TIME"] = samples["ISO_TIME"].dt.strftime(ISO_TIME_FORMAT)
    return samples[OUTPUT_COLUMNS]


def main() -> None:
    raw = load_raw(download_raw())
    samples = build_samples(raw)
    samples.to_csv(SAMPLES_PATH, index=False)

    print(f"Rows: {len(samples):,}")
    print(f"Storms: {samples['SID'].nunique():,}")
    print(f"RI rate: {samples['RI'].mean():.2%}")
    print(f"Saved {SAMPLES_PATH}")


if __name__ == "__main__":
    main()
