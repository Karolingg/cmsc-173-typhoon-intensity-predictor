"""Stage 1: build the labelled sample table from IBTrACS West Pacific best-track data.

Keeps seasons through LAST_SEASON only, so a later download cannot silently change the
sample table (DECISIONS.md 20).

Reads:  data/ibtracs.WP.list.v04r01.csv (downloaded from NOAA NCEI if missing)
Writes: data/samples.csv, figs/eda_ri_by_season.png, figs/eda_ri_by_month.png

Source: https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter

from common import FEATURES, TRAIN_END

DATA_DIR = Path("data")
FIG_DIR = Path("figs")
RAW_PATH = DATA_DIR / "ibtracs.WP.list.v04r01.csv"
SAMPLES_PATH = DATA_DIR / "samples.csv"
SEASON_FIGURE_PATH = FIG_DIR / "eda_ri_by_season.png"
MONTH_FIGURE_PATH = FIG_DIR / "eda_ri_by_month.png"
RAW_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-"
    "climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv"
)

RAW_COLUMNS = ["SID", "SEASON", "ISO_TIME", "LAT", "LON", "USA_WIND", "DIST2LAND", "TRACK_TYPE"]

# Newest season with finalized best tracks. The downloaded file can already list later
# seasons, so pin it here and the sample table stays the same between runs (DECISIONS.md 20).
LAST_SEASON = 2024

SYNOPTIC_HOURS = (0, 6, 12, 18)  # keep a regular 6 h step, so 4 rows = 24 h
STEPS_24H = 4
LABEL_GAP = pd.Timedelta(hours=24)
RI_THRESHOLD = 30
WIND_CEILING = 100  # kt; stronger storms are dropped (DECISIONS.md 4)
ISO_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

OUTPUT_COLUMNS = ["SID", "SEASON", "ISO_TIME", *FEATURES, "RI"]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Same palette as figs/pr_curve.png and figs/rolling.png, so the figures read as one set.
LINE_COLOR = "#257de0"
SPLIT_COLOR = "#f47230"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"


def download_raw(path: Path = RAW_PATH) -> Path:
    if path.exists():
        print(f"Using existing {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".csv.part")
    print(f"Downloading {RAW_URL} -> {path} (about 115 MB)")
    urlretrieve(RAW_URL, partial)
    partial.replace(path)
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
    for column in ["USA_WIND", "DIST2LAND"]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return raw


def build_samples(raw: pd.DataFrame) -> pd.DataFrame:
    # Provisional seasons are dropped before the row filters, so the sample table and
    # every table built from it stay fixed while a season is still being revised.
    in_range = raw["SEASON"].le(LAST_SEASON)
    print(f"Dropped {int((~in_range).sum()):,} rows from seasons after {LAST_SEASON}")

    df = raw.loc[
        in_range
        & raw["TRACK_TYPE"].eq("main")
        & raw["ISO_TIME"].dt.hour.isin(SYNOPTIC_HOURS)
        & raw["ISO_TIME"].dt.minute.eq(0)
    ].dropna(subset=["USA_WIND", "DIST2LAND"])
    df = df.sort_values(["SID", "ISO_TIME"]).reset_index(drop=True)

    # Per-storm shifts so no row sees another storm (DECISIONS.md 5).
    # Features use the past only: 1, 2 and 4 rows back are 6, 12 and 24 h.
    by_storm = df.groupby("SID")
    dw6 = df["USA_WIND"] - by_storm["USA_WIND"].shift(1)
    dw12 = df["USA_WIND"] - by_storm["USA_WIND"].shift(2)
    dw24 = df["USA_WIND"] - by_storm["USA_WIND"].shift(STEPS_24H)
    dlat6 = df["LAT"] - by_storm["LAT"].shift(1)
    dlon6 = df["LON"] - by_storm["LON"].shift(1)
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

    samples = samples.dropna(subset=["dw6", "dw12", "dw24", "dlat6", "dlon6"])

    # LAT and LON come in multiples of 0.1 deg, so the 6 h offsets are too;
    # rounding drops the binary float noise that subtraction leaves behind.
    samples[["dlat6", "dlon6"]] = samples[["dlat6", "dlon6"]].round(1)

    for column in ["USA_WIND", "dw6", "dw12", "dw24"]:
        samples[column] = samples[column].astype(int)

    samples = samples.sort_values(["SEASON", "SID", "ISO_TIME"]).reset_index(drop=True)
    samples["ISO_TIME"] = samples["ISO_TIME"].dt.strftime(ISO_TIME_FORMAT)
    return samples[OUTPUT_COLUMNS]


def print_class_balance(samples: pd.DataFrame) -> None:
    """Print the RI = 0 and RI = 1 counts overall and per split (issue #8)."""
    in_train = samples["SEASON"] <= TRAIN_END
    groups = [
        ("all", samples),
        (f"train (through {TRAIN_END})", samples.loc[in_train]),
        (f"test ({TRAIN_END + 1} onward)", samples.loc[~in_train]),
    ]
    print("Class balance, RI = 0 / RI = 1:")
    for name, part in groups:
        no_ri = int(part["RI"].eq(0).sum())
        ri = int(part["RI"].eq(1).sum())
        print(f"  {name}: {no_ri:,} / {ri:,} ({part['RI'].mean():.2%} RI)")


def style_axes(ax: Axes) -> None:
    """Match the look of figs/pr_curve.png and figs/rolling.png."""
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)


def plot_ri_by_season(samples: pd.DataFrame, path: Path = SEASON_FIGURE_PATH) -> None:
    """RI rate per season (line), with the 2012/2013 train-test split marked (issue #8)."""
    rates = samples.groupby("SEASON")["RI"].mean()
    train_rate = samples.loc[samples["SEASON"] <= TRAIN_END, "RI"].mean()
    test_rate = samples.loc[samples["SEASON"] > TRAIN_END, "RI"].mean()
    split = TRAIN_END + 0.5  # the split sits between two seasons, so it has no row of its own

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.axvspan(split, rates.index.max(), color=SPLIT_COLOR, alpha=0.06)
    ax.axvline(split, color=SPLIT_COLOR, linestyle="--", linewidth=1.5)
    ax.plot(rates.index, rates.to_numpy(), color=LINE_COLOR, linewidth=1.8)

    ax.set_xlim(rates.index.min() - 1, rates.index.max() + 1)
    ax.set_ylim(0, rates.max() * 1.15)
    first_tick = -(-int(rates.index.min()) // 10) * 10  # round the first decade up
    ax.set_xticks(range(first_tick, int(rates.index.max()) + 1, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Season", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("RI rate (% of samples in season)", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        f"RI rate per season, with the {TRAIN_END}/{TRAIN_END + 1} train-test split",
        color=INK_PRIMARY,
        loc="left",
        fontsize=13,
        pad=24,
    )
    ax.annotate(
        f"Mean RI rate: train {train_rate:.1%} (through {TRAIN_END}), "
        f"test {test_rate:.1%} ({TRAIN_END + 1} onward)",
        xy=(0, 1.01),
        xycoords="axes fraction",
        ha="left",
        va="bottom",
        fontsize=9,
        color=INK_SECONDARY,
    )
    style_axes(ax)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ri_by_month(samples: pd.DataFrame, path: Path = MONTH_FIGURE_PATH) -> None:
    """RI rate per month (bars), with the sample count labelled on each bar (issue #8)."""
    stats = samples.groupby("month")["RI"].agg(["mean", "size"])
    months = list(range(1, 13))  # every month, even one without samples
    rates = stats["mean"].reindex(months)
    counts = stats["size"].reindex(months).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(months, rates, color=LINE_COLOR, width=0.7)
    # The count sits on top of its bar; there is no second y-axis for it.
    for bar, count in zip(bars, counts):
        ax.annotate(
            f"n={count:,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK_SECONDARY,
        )

    ax.set_xticks(months)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_xlim(months[0] - 0.6, months[-1] + 0.6)
    ax.set_ylim(0, rates.max() * 1.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Month", color=INK_SECONDARY, fontsize=11)
    ax.set_ylabel("RI rate (% of samples in month)", color=INK_SECONDARY, fontsize=11)
    ax.set_title(
        "RI rate by month, with the sample count per month",
        color=INK_PRIMARY,
        loc="left",
        fontsize=13,
    )
    style_axes(ax)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    raw = load_raw(download_raw())
    samples = build_samples(raw)
    samples.to_csv(SAMPLES_PATH, index=False)

    print(f"Rows: {len(samples):,}")
    print(f"Storms: {samples['SID'].nunique():,}")
    print(f"Seasons: {samples['SEASON'].min()}-{samples['SEASON'].max()}")
    print(f"RI rate: {samples['RI'].mean():.2%}")
    in_train = samples["SEASON"] <= TRAIN_END
    print(
        f"RI rate train / test: {samples.loc[in_train, 'RI'].mean():.2%} / "
        f"{samples.loc[~in_train, 'RI'].mean():.2%}"
    )
    print_class_balance(samples)
    print(f"Saved {SAMPLES_PATH}")

    plot_ri_by_season(samples)
    plot_ri_by_month(samples)
    print(f"Saved {SEASON_FIGURE_PATH}")
    print(f"Saved {MONTH_FIGURE_PATH}")


if __name__ == "__main__":
    main()
