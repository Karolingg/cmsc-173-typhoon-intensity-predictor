"""Stage 8: sea surface temperature, wind shear and mid-level humidity at each sample.

Reads:  data/samples.csv
Writes: data/samples_env.csv
Downloads into data/env/ (gitignored). A later run reuses those files.

SST is the previous calendar day's NOAA OISST, so the field does not include the sample's
own hour or the storm's same-day cold wake. Shear and humidity are the NCEP/NCAR analysis
at the sample's own 6-hour time, which is the latest analysis a warning at that hour could use.
Both are means inside a 500 km radius. The 0.25° OISST grid is read at 1° spacing
(horizStride=4); a full-resolution daily archive is too large for a fresh clone.
"""

import shutil
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

DATA_DIR = Path("data")
ENV_DIR = DATA_DIR / "env"
SAMPLES_PATH = DATA_DIR / "samples.csv"
OUTPUT_PATH = DATA_DIR / "samples_env.csv"
# Same end year as 01_prep.LAST_SEASON. Checked in main.
LAST_SEASON = 2024
# First season whose previous day still falls inside the OISST record (OISST starts late 1981).
FIRST_SEASON = 1982
RADIUS_KM = 500
EARTH_RADIUS_KM = 6371.0
N_WORKERS = 6
NORTH, SOUTH, WEST, EAST = 58, -2, 55, 270
# 200 minus 850 hPa is the usual deep-shear layer. 500 and 700 hPa are the mid-level humidity layer.
SHEAR_LEVELS = (200, 850)
RH_LEVELS = (500, 700)
ENV_FEATURES = ("sst_c", "shear_ms", "rh_mid")

NCEP_VARS = (
    ("uwnd", 200),
    ("uwnd", 850),
    ("vwnd", 200),
    ("vwnd", 850),
    ("rhum", 500),
    ("rhum", 700),
)


def ssl_context() -> ssl.SSLContext:
    """The system Python on this machine does not see the macOS certificate store."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def ncep_url(var: str, year: int, level: int) -> str:
    return (
        "https://psl.noaa.gov/thredds/ncss/grid/Datasets/ncep.reanalysis/pressure/"
        f"{var}.{year}.nc?var={var}&north={NORTH}&south={SOUTH}&west={WEST}&east={EAST}"
        f"&time_start={year}-01-01T00:00:00Z&time_end={year}-12-31T18:00:00Z"
        f"&vertCoord={level}&accept=netcdf3"
    )


def sst_url(year: int) -> str:
    # horizStride=4 keeps every fourth 0.25° cell, which is 1° spacing.
    return (
        "https://psl.noaa.gov/thredds/ncss/grid/Datasets/noaa.oisst.v2.highres/"
        f"sst.day.mean.{year}.nc?var=sst&north={NORTH}&south={SOUTH}&west={WEST}&east={EAST}"
        f"&time_start={year}-01-01T00:00:00Z&time_end={year}-12-31T00:00:00Z"
        f"&horizStride=4&accept=netcdf3"
    )


def ncep_path(var: str, year: int, level: int) -> Path:
    return ENV_DIR / "ncep" / f"{var}_{level}_{year}.nc"


def sst_path(year: int) -> Path:
    return ENV_DIR / "oisst" / f"sst_{year}.nc"


def download_jobs() -> list[tuple[str, Path]]:
    jobs = []
    # 1981 is only there so a 1 Jan 1982 sample can see 31 Dec 1981.
    for year in range(FIRST_SEASON - 1, LAST_SEASON + 1):
        jobs.append((sst_url(year), sst_path(year)))
    for year in range(FIRST_SEASON, LAST_SEASON + 1):
        for var, level in NCEP_VARS:
            jobs.append((ncep_url(var, year, level), ncep_path(var, year, level)))
    return jobs


def download_one(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 1000:
        return f"have {dest.name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".nc.part")
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=600, context=ssl_context()) as response:
        with partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    try:
        handle = netcdf_file(partial, mmap=False)
        names = list(handle.variables)
        handle.close()
    except Exception as error:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name} is not a netCDF file") from error
    if not names:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name} has no variables")
    partial.replace(dest)
    return f"saved {dest.name}"


def download_all() -> None:
    jobs = download_jobs()
    pending = [(url, dest) for url, dest in jobs if not (dest.exists() and dest.stat().st_size > 1000)]
    print(f"environment files: {len(jobs) - len(pending)} present, {len(pending)} to download", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = {pool.submit(download_retry, url, dest): dest for url, dest in pending}
        for future in as_completed(futures):
            dest = futures[future]
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failures.append(f"{dest.name}: {error}")
                print(f"FAILED {dest.name}: {error}", flush=True)
    if failures:
        raise RuntimeError("environment download failed: " + "; ".join(failures))


def download_retry(url: str, dest: Path) -> str:
    last_error = None
    for attempt in range(4):
        try:
            return download_one(url, dest)
        except Exception as error:
            last_error = error
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(last_error)


def decode_time(values: np.ndarray, units: str) -> np.ndarray:
    unit, _, rest = units.strip().partition(" since ")
    origin = np.datetime64(rest.strip()[:10])
    if unit.startswith("hour"):
        hours = np.rint(values).astype(np.int64)
        return origin.astype("datetime64[h]") + hours.astype("timedelta64[h]")
    if unit.startswith("day"):
        days = np.rint(values).astype(np.int64)
        return origin + days.astype("timedelta64[D]")
    raise RuntimeError(f"unrecognised time units: {units}")


def read_grid(path: Path, varname: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    handle = netcdf_file(path)
    try:
        lat = np.array(handle.variables["lat"][:], dtype=float)
        lon = np.array(handle.variables["lon"][:], dtype=float)
        raw_time = np.array(handle.variables["time"][:], dtype=float)
        units = handle.variables["time"].units
        if isinstance(units, bytes):
            units = units.decode()
        values = np.array(handle.variables[varname][:], dtype=float)
    finally:
        handle.close()
    if values.ndim == 4:
        values = values[:, 0, :, :]
    values[np.abs(values) > 1e10] = np.nan
    return lat, lon, decode_time(raw_time, units), values


def disk_mean(field: np.ndarray, lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> float:
    """Mean of grid cells whose centres lie inside RADIUS_KM of the storm."""
    phi1 = np.deg2rad(lat0)
    phi2 = np.deg2rad(lat)[:, None]
    dphi = phi2 - phi1
    dlon = np.deg2rad(((lon[None, :] - lon0 + 180) % 360) - 180)
    haversine = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2) ** 2
    distance = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
    chosen = field[distance <= RADIUS_KM]
    chosen = chosen[np.isfinite(chosen)]
    if chosen.size == 0:
        return np.nan
    return float(chosen.mean())


def build_table(samples: pd.DataFrame) -> pd.DataFrame:
    samples = samples.copy()
    samples["ISO_TIME"] = pd.to_datetime(samples["ISO_TIME"])
    keep = samples["SEASON"].between(FIRST_SEASON, LAST_SEASON)
    print(
        f"environment rows: {int(keep.sum())} in {FIRST_SEASON}-{LAST_SEASON}, "
        f"{int((~keep).sum())} earlier seasons left without these fields"
    )
    work = samples.loc[keep].copy()
    work["time_h"] = work["ISO_TIME"].to_numpy(dtype="datetime64[h]")
    work["sst_day"] = work["ISO_TIME"].to_numpy(dtype="datetime64[D]") - np.timedelta64(1, "D")

    sst_c = np.full(len(work), np.nan)
    shear_ms = np.full(len(work), np.nan)
    rh_mid = np.full(len(work), np.nan)
    years = work["ISO_TIME"].dt.year.to_numpy()

    sst_cache: dict[np.datetime64, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for year in range(FIRST_SEASON - 1, LAST_SEASON + 1):
        lat, lon, times, values = read_grid(sst_path(year), "sst")
        # OISST fill and land show up as large negatives once the netCDF fill is decoded.
        values[(values < -2) | (values > 45)] = np.nan
        # Daily OISST stamps are calendar days. Keep one field per day.
        days = times.astype("datetime64[D]")
        for index, day in enumerate(days):
            if int(str(day)[:4]) > LAST_SEASON:
                continue
            sst_cache[day] = (lat, lon, values[index])
        print(f"sst {year}: {len(days)} days", flush=True)

    positions = {index: position for position, index in enumerate(work.index)}
    for year in range(FIRST_SEASON, LAST_SEASON + 1):
        grids = {}
        lat = lon = None
        for var, level in NCEP_VARS:
            grid_lat, grid_lon, times, values = read_grid(ncep_path(var, year, level), var)
            if lat is None:
                lat, lon = grid_lat, grid_lon
            elif not (np.allclose(lat, grid_lat) and np.allclose(lon, grid_lon)):
                raise RuntimeError(f"{var} {level} {year} is not on the same grid as the other levels")
            grids[(var, level)] = (times, values)
        year_rows = work.index[years == year]
        hits = 0
        for index in year_rows:
            row = work.loc[index]
            slot = positions[index]
            sst_field = sst_cache.get(row.sst_day)
            if sst_field is not None:
                sst_c[slot] = disk_mean(sst_field[2], sst_field[0], sst_field[1], row.LAT, row.LON)
            winds = {}
            complete = True
            for key, (times, values) in grids.items():
                matches = np.where(times == row.time_h)[0]
                if len(matches) != 1:
                    complete = False
                    break
                winds[key] = disk_mean(values[matches[0]], lat, lon, row.LAT, row.LON)
            if complete and all(np.isfinite(item) for item in winds.values()):
                u_shear = winds[("uwnd", 200)] - winds[("uwnd", 850)]
                v_shear = winds[("vwnd", 200)] - winds[("vwnd", 850)]
                shear_ms[slot] = float(np.hypot(u_shear, v_shear))
                rh_mid[slot] = float(np.mean([winds[("rhum", 500)], winds[("rhum", 700)]]))
                hits += 1
        print(f"ncep {year}: {hits} of {len(year_rows)} rows matched an analysis", flush=True)

    work["sst_c"] = np.round(sst_c, 2)
    work["shear_ms"] = np.round(shear_ms, 2)
    work["rh_mid"] = np.round(rh_mid, 2)
    work["ISO_TIME"] = work["ISO_TIME"].dt.strftime("%Y-%m-%d %H:%M:%S")
    work = work.drop(columns=["time_h", "sst_day"])
    finite = work[list(ENV_FEATURES)].notna().all(axis=1)
    print(
        f"complete environment rows: {int(finite.sum())} of {len(work)} "
        f"(sst {int(work.sst_c.notna().sum())}, shear {int(work.shear_ms.notna().sum())}, "
        f"rh {int(work.rh_mid.notna().sum())})"
    )
    return work


def main() -> None:
    prep_text = Path(__file__).with_name("01_prep.py").read_text()
    if f"LAST_SEASON = {LAST_SEASON}" not in prep_text:
        raise RuntimeError("08_environment.LAST_SEASON does not match 01_prep.py")
    download_all()
    if "--download-only" in sys.argv:
        print("DONE: environment grids")
        return
    samples = pd.read_csv(SAMPLES_PATH)
    table = build_table(samples)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
