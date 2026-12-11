"""Stage 11: case studies of two test-season typhoons that hit the Philippines.

Reads:  data/samples.csv
Writes: results/case_study.csv, figs/case_haiyan.png, figs/case_rai.png and a .gif of each

Gradient boosting is fitted on 1945-2012 exactly as in 02_models.py. The warning threshold is the
10% false-alarm point on the whole 2013-2024 test set, the same one behind the headline recall.
Each figure shows one storm's wind and its RI score every 6 hours, and which RI moments were warned.
Each GIF reveals the same figure 6 hours at a time, the order a forecaster would have seen it.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import pandas as pd

from common import FEATURES, load_samples, threshold_at_fpr

RESULTS_PATH = Path("results/case_study.csv")
CASES = {
    "2013306N07162": ("Haiyan (Yolanda), November 2013", Path("figs/case_haiyan.png")),
    "2021346N05145": ("Rai (Odette), December 2021", Path("figs/case_rai.png")),
}
BOOSTING_COLOR = "#f2a600"
RI_BAND = "#f3e3e3"
GAP_BAND = "#f2f2f2"
INK_PRIMARY = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS_LINE = "#c2c2c2"
SLOT = pd.Timedelta(hours=3)
STEP = pd.Timedelta(hours=6)
FRAME_MS = 500
HOLD_FRAMES = 6
GIF_DPI = 100


def load_models_stage() -> ModuleType:
    """Load 02_models.py so the model settings live in one place (a module name cannot start with a digit)."""
    path = Path(__file__).with_name("02_models.py")
    spec = importlib.util.spec_from_file_location("models_stage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_test(models_stage: ModuleType, samples: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    train, test = models_stage.split_by_season(samples)
    model = models_stage.build_models("tuned")["gradient_boosting"]
    model.fit(train[FEATURES], train.RI)
    scores = model.predict_proba(test[FEATURES])[:, 1]
    threshold = threshold_at_fpr(test.RI.to_numpy(), scores, models_stage.MAX_FPR)
    return test.assign(score=scores, warned=scores >= threshold), threshold


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)


def with_gaps(times: pd.Series, values: pd.Series) -> tuple[list, list]:
    """Insert a break wherever 6-hourly samples are missing, so lines never bridge a gap."""
    xs, ys = [], []
    for i, (time, value) in enumerate(zip(times, values)):
        if i and time - times.iloc[i - 1] > STEP:
            xs.append(time - STEP)
            ys.append(float("nan"))
        xs.append(time)
        ys.append(value)
    return xs, ys


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def draw_case(
    wind_ax: plt.Axes, score_ax: plt.Axes, storm: pd.DataFrame, title: str, threshold: float, shown: int
) -> None:
    """Wind on top, RI score below, on one time axis, for the first `shown` rows; shaded slots are RI moments.

    Gaps are times outside the samples; for these two storms, winds of 100 kt or more (DECISIONS.md 4).
    """
    times = pd.to_datetime(storm.ISO_TIME)
    ri = storm.RI.eq(1).to_numpy()[:shown]
    warned = storm.warned.to_numpy()[:shown]
    visible = storm.iloc[:shown]
    seen = times[:shown]
    gaps = [(times[i - 1], times[i]) for i in range(1, shown) if times[i] - times[i - 1] > STEP]

    for ax in (wind_ax, score_ax):
        for time in seen[ri]:
            ax.axvspan(time - SLOT, time + SLOT, color=RI_BAND, linewidth=0)
        for gap_start, gap_end in gaps:
            ax.axvspan(gap_start + SLOT, gap_end - SLOT, color=GAP_BAND, linewidth=0)
    for gap_start, gap_end in gaps:
        wind_ax.text(
            gap_start + (gap_end - gap_start) / 2, 50, "100 kt or more:\nnot in samples", ha="center", va="top",
            fontsize=9, color=INK_SECONDARY,
        )

    wind_ax.plot(*with_gaps(seen, visible.USA_WIND), marker="o", markersize=5, linewidth=2, color=INK_PRIMARY)
    wind_ax.set_ylabel("Max wind (kt)", color=INK_SECONDARY, fontsize=11)
    wind_ax.set_ylim(0, 110)

    score_ax.plot(*with_gaps(seen, visible.score), linewidth=2, color=BOOSTING_COLOR, label="Gradient boosting RI score")
    score_ax.scatter(
        seen[warned], visible.score[warned], s=90, color=BOOSTING_COLOR, edgecolor="white",
        linewidth=1.5, zorder=3, label="Warning issued",
    )
    score_ax.scatter(
        seen[~warned], visible.score[~warned], s=70, facecolor="white", edgecolor=BOOSTING_COLOR,
        linewidth=2, zorder=3, label="No warning",
    )
    score_ax.axhline(threshold, linestyle="--", linewidth=1.5, color=INK_SECONDARY)
    score_ax.annotate(
        f"Warning threshold ({threshold:.2f}, 10% false alarms)", xy=(times.iloc[-1], threshold),
        xytext=(0, 5), textcoords="offset points", ha="right", fontsize=9, color=INK_SECONDARY,
    )
    score_ax.set_ylabel("RI score", color=INK_SECONDARY, fontsize=11)
    score_ax.set_ylim(0, 1)
    score_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    score_ax.set_xlabel("Time (UTC). Pink = RI ahead (wind +30 kt within 24 h)", color=INK_SECONDARY, fontsize=11)

    for ax in (wind_ax, score_ax):
        style(ax)
    legend = score_ax.legend(loc="upper left", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_PRIMARY)

    caught = int((ri & warned).sum())
    false_alarms = int((~ri & warned).sum())
    so_far = "" if shown == len(storm) else " so far"
    if ri.any():
        status = f"warned at {caught} of {plural(int(ri.sum()), 'RI moment')}{so_far}"
    else:
        status = "no RI yet"
    wind_ax.set_title(
        f"{title}: {status}, {plural(false_alarms, 'false alarm')}", color=INK_PRIMARY, loc="left", fontsize=13,
    )


def case_axes() -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    fig, (wind_ax, score_ax) = plt.subplots(
        2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]}
    )
    return fig, wind_ax, score_ax


def plot_case(storm: pd.DataFrame, title: str, threshold: float, path: Path) -> None:
    fig, wind_ax, score_ax = case_axes()
    draw_case(wind_ax, score_ax, storm, title, threshold, len(storm))
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def animate_case(storm: pd.DataFrame, title: str, threshold: float, path: Path) -> None:
    """Reveal the storm one 6-hourly row per frame, then hold the full figure."""
    fig, wind_ax, score_ax = case_axes()
    draw_case(wind_ax, score_ax, storm, title, threshold, len(storm))
    fig.tight_layout()
    xlim = wind_ax.get_xlim()

    def frame(shown: int) -> None:
        wind_ax.clear()
        score_ax.clear()
        draw_case(wind_ax, score_ax, storm, title, threshold, shown)
        wind_ax.set_xlim(xlim)

    frames = list(range(1, len(storm) + 1)) + [len(storm)] * HOLD_FRAMES
    animation = FuncAnimation(fig, frame, frames=frames, interval=FRAME_MS)
    animation.save(path, writer=PillowWriter(fps=1000 / FRAME_MS), dpi=GIF_DPI)
    plt.close(fig)


def main() -> None:
    scored, threshold = score_test(load_models_stage(), load_samples())
    cases = scored[scored.SID.isin(CASES)].sort_values(["SID", "ISO_TIME"])
    columns = ["SID", "ISO_TIME", "LAT", "LON", "USA_WIND", "DIST2LAND", "dw24", "RI", "score", "warned"]
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    cases[columns].round(3).to_csv(RESULTS_PATH, index=False)
    print(f"Warning threshold at 10% false alarms: {threshold:.3f}")
    print(f"Saved {RESULTS_PATH}")

    for sid, (title, path) in CASES.items():
        storm = cases[cases.SID == sid]
        ri = storm.RI.eq(1)
        first_ri_warned = bool(storm.warned[ri].iloc[0])
        print(
            f"{title}: {len(storm)} moments, RI {int(ri.sum())}, warned RI {int((ri & storm.warned).sum())}, "
            f"false alarms {int((~ri & storm.warned).sum())}, first RI moment warned {first_ri_warned}"
        )
        storm = storm.reset_index(drop=True)
        plot_case(storm, title, threshold, path)
        animate_case(storm, title, threshold, path.with_suffix(".gif"))
        print(f"Saved {path} and {path.with_suffix('.gif')}")


if __name__ == "__main__":
    main()
