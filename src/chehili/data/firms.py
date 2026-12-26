"""NASA FIRMS VIIRS 375 m hotspots: download (area API), filter, and group into fire events.

Grouping rule (Projects.pdf, Project 6): hotspots <= 1 km and <= 2 days apart belong to the same fire
(transitive: connected components of that graph). Each event keeps its first detection (time and place).
"""

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from chehili.settings import get_settings, load_config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------------------------------------
def _windows(start: date, end: date, step: int) -> list[tuple[date, int]]:
    """(window start, n days) covering [start, end] with windows of at most `step` days."""
    out, d = [], start
    while d <= end:
        n = min(step, (end - d).days + 1)
        out.append((d, n))
        d += timedelta(days=n)
    return out


def _quota_exhausted(url: str) -> bool:
    """FIRMS answers 'Invalid MAP_KEY.' when the 10-minute quota is used up; check the key's status."""
    key = url.split("/csv/")[1].split("/", maxsplit=1)[0] if "/csv/" in url else ""
    try:
        st = requests.get(
            f"https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY={key}", timeout=60
        ).json()
        return st["current_transactions"] >= st["transaction_limit"] - 20
    except (requests.RequestException, ValueError, KeyError):
        return False


def _get(url: str, retries: int = 5, quota_waits: int = 20) -> str:
    """GET with retries. When the MAP_KEY quota (transactions per 10 min) is exhausted, wait for it to refill."""
    attempt = waits = 0
    msg = ""
    while attempt < retries:
        try:
            r = requests.get(url, timeout=120)
            text = r.text
            if "transaction limit" in text.lower() or (
                "invalid map_key" in text.lower() and _quota_exhausted(url)
            ):
                if waits >= quota_waits:
                    raise RuntimeError(f"FIRMS quota still exhausted after {waits} waits")
                waits += 1
                log.info("FIRMS quota exhausted; waiting 60 s (%d/%d)", waits, quota_waits)
                time.sleep(60)
                continue
            if r.status_code == 200 and not text.lstrip().lower().startswith(("invalid", "error")):
                return text
            msg = text[:200]
        except requests.RequestException as exc:
            msg = str(exc)
        attempt += 1
        time.sleep(3 * attempt)
    raise RuntimeError(f"FIRMS request failed after {retries} tries: {msg}")


def download_source(
    source: str,
    start: date,
    end: date,
    bbox: tuple[float, float, float, float],
    out_csv: Path,
    workers: int = 4,
) -> pd.DataFrame:
    """Download one FIRMS source (e.g. VIIRS_NOAA20_SP) for [start, end] inside bbox (lon/lat) to a CSV."""
    cfg = load_config("datasets")["firms"]
    key = get_settings().require("firms_map_key")
    area = ",".join(f"{v:.4f}" for v in bbox)
    urls = [
        f"{cfg['api']}/{key}/{source}/{area}/{n}/{d.isoformat()}"
        for d, n in _windows(start, end, cfg["max_day_range"])
    ]
    with ThreadPoolExecutor(workers) as ex:
        texts = list(ex.map(_get, urls))
    frames = [pd.read_csv(io.StringIO(t)) for t in texts if t.strip() and "\n" in t.strip()]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(df):
        df["source"] = source
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info("%s %s..%s: %d rows -> %s", source, start, end, len(df), out_csv)
    return df


def clip_bbox(df: pd.DataFrame, bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Rows with (longitude, latitude) inside bbox = (west, south, east, north), degrees EPSG:4326."""
    w, s, e, n = bbox
    ok = df["longitude"].between(w, e) & df["latitude"].between(s, n)
    return df[ok].reset_index(drop=True)


def download_country_archive(
    base: str,
    sensor: str,
    source: str,
    years: list[int],
    countries: list[str],
    bbox: tuple[float, float, float, float],
    out_csv: Path,
) -> pd.DataFrame:
    """FIRMS yearly per-country archive (standard processing; no MAP_KEY) clipped to bbox, one CSV.

    URL pattern `{base}/{sensor}/{year}/{sensor}_{year}_{country}.csv` (checked 2026-12-06). A missing
    year/country fails loudly: a gap would read as 'no fire'.
    """
    frames = []
    for y in years:
        for c in countries:
            url = f"{base}/{sensor}/{y}/{sensor}_{y}_{c}.csv"
            r = requests.get(url, timeout=300)
            if r.status_code != 200 or not r.text.startswith("latitude"):
                raise RuntimeError(f"FIRMS archive {url}: HTTP {r.status_code} {r.text[:120]!r}")
            df = clip_bbox(pd.read_csv(io.StringIO(r.text)), bbox)
            log.info("%s %s %s: %d rows in bbox", sensor, y, c, len(df))
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["source"] = source
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info("%s: %d rows -> %s", source, len(df), out_csv)
    return df


def data_availability() -> pd.DataFrame:
    """FIRMS table of first/last available dates per source."""
    key = get_settings().require("firms_map_key")
    txt = _get(f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{key}/all")
    return pd.read_csv(io.StringIO(txt))


# --------------------------------------------------------------------------------------------------------
# cleaning and grouping
# --------------------------------------------------------------------------------------------------------
def load_hotspots(csv_paths: list[Path | tuple[Path, str | None, str | None]]) -> pd.DataFrame:
    """Read FIRMS CSVs, add UTC acquisition datetime, drop exact duplicates (SP and NRT overlap).

    Each item is a path or (path, from, to): ISO dates, inclusive, applied to `acq_date` (None = open).
    When the same detection exists in standard processing (SP) and NRT, the SP row is kept.
    """
    frames = []
    for item in csv_paths:
        p, d0, d1 = (item, None, None) if isinstance(item, Path) else item
        if p.stat().st_size == 0:
            continue
        f = pd.read_csv(p)
        if len(f) and d0:
            f = f[f["acq_date"] >= d0]
        if len(f) and d1:
            f = f[f["acq_date"] <= d1]
        frames.append(f)
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True)
    hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
    df["acq_datetime"] = pd.to_datetime(df["acq_date"] + " " + hhmm, format="%Y-%m-%d %H%M", utc=True)
    df["is_sp"] = df["source"].str.endswith("_SP")
    df = df.sort_values("is_sp", ascending=False)
    df["satellite"] = df["satellite"].astype(str)
    if "version" in df:
        df["version"] = df["version"].astype(str)  # SP: 2 / 2.0; NRT: "2.0NRT" (mixed types break parquet)
    df = df.drop_duplicates(subset=["latitude", "longitude", "acq_datetime", "satellite"], keep="first")
    # Consistent sensor set over time: NRT rows (any satellite, incl. NOAA-21) are used only after the end
    # of the SP archive, so earlier years are never compared with a period observed by an extra satellite.
    if df["is_sp"].any():
        sp_end = df.loc[df["is_sp"], "acq_datetime"].max().normalize() + pd.Timedelta(days=1)
        df = df[df["is_sp"] | (df["acq_datetime"] >= sp_end)]
    return df.sort_values("acq_datetime").reset_index(drop=True)


def filter_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    """Keep vegetation fires (type 0 when the column exists), confidence nominal/high.

    NRT rows have no `type`; they are kept and flagged (`type_missing`). Season filtering is done on events.
    """
    cfg = load_config("datasets")["labels"]
    out = df.copy()
    out["confidence"] = out["confidence"].astype(str).str.lower().str[0]
    out = out[out["confidence"].isin(cfg["confidence"])]
    if "type" in out.columns:
        out["type_missing"] = out["type"].isna()
        out = out[out["type"].isna() | (out["type"] == cfg["vegetation_type"])]
    else:
        out["type_missing"] = True
    return out.reset_index(drop=True)


def drop_heat_sources(hot: pd.DataFrame, sources: list[dict], to_xy) -> pd.DataFrame:
    """Remove the detections within `radius_m` of known industrial heat sources (D-033).

    `hot` has x, y in metres; `to_xy(lon, lat)` projects EPSG:4326 degrees to the same CRS.
    """
    keep = np.ones(len(hot), bool)
    for s in sources:
        x, y = to_xy(np.array([s["lon"]]), np.array([s["lat"]]))
        near = np.hypot(hot["x"].to_numpy() - x[0], hot["y"].to_numpy() - y[0]) <= s["radius_m"]
        log.info("heat source '%s': %d detections removed", s["name"], int(near.sum()))
        keep &= ~near
    return hot[keep].reset_index(drop=True)


def group_events(
    x_m: np.ndarray, y_m: np.ndarray, t: pd.Series, max_dist_m: float = 1000.0, max_days: float = 2.0
) -> np.ndarray:
    """Event label per hotspot: connected components of the graph 'distance <= max_dist_m and
    |time difference| <= max_days' (transitive). Coordinates in metres (projected CRS)."""
    n = len(x_m)
    if n == 0:
        return np.zeros(0, int)
    xy = np.c_[x_m, y_m]
    pairs = cKDTree(xy).query_pairs(max_dist_m, output_type="ndarray")
    tt = (
        pd.to_datetime(pd.Series(t), utc=True)
        .dt.tz_convert(None)
        .to_numpy()
        .astype("datetime64[s]")
        .astype("int64")
        / 86400.0
    )
    if len(pairs):
        keep = np.abs(tt[pairs[:, 0]] - tt[pairs[:, 1]]) <= max_days
        pairs = pairs[keep]
    adj = (
        coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        if len(pairs)
        else coo_matrix((n, n))
    )
    _, labels = connected_components(adj, directed=False)
    return labels


def summarise_events(hot: pd.DataFrame, labels: np.ndarray, strongest_first: bool = False) -> pd.DataFrame:
    """One row per event: first detection (time, lon/lat, x/y), hotspot count, duration, satellites.

    Several pixels often share the first overpass. `strongest_first` places the event at the one with the highest
    FRP (D-034), whatever the row order. Without it (course version) the choice depends on the row order.
    """
    h = hot.assign(event=labels)
    if strongest_first:
        h = h.sort_values(["acq_datetime", "frp", "latitude", "longitude"], ascending=[True, False, True, True])
    else:
        h = h.sort_values("acq_datetime")
    first = h.groupby("event").first()
    agg = h.groupby("event").agg(
        n_hotspots=("acq_datetime", "size"),
        last_datetime=("acq_datetime", "max"),
        satellites=("satellite", lambda s: ",".join(sorted(set(s)))),
        frp_sum=("frp", "sum"),
        any_type_missing=("type_missing", "any"),
    )
    ev = first[["acq_datetime", "latitude", "longitude", "x", "y"]].join(agg)
    ev = ev.rename(columns={"acq_datetime": "start"})
    ev["duration_h"] = (ev["last_datetime"] - ev["start"]).dt.total_seconds() / 3600
    ev["year"] = ev["start"].dt.year
    ev["month"] = ev["start"].dt.month
    return ev.reset_index()


def fire_ids(start: pd.Series, latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """Stable fire id from the first detection: `YYYYMMDDThhmm_LAT_LON` (UTC minute, degrees EPSG:4326, 3 decimals).

    It uses nothing but the fire itself, so row order and other fires never change it. Several pixels in the first
    minute: the one with the highest FRP, then the southernmost, then the westernmost (`summarise_events` with
    `strongest_first`). Two fires cannot share an id: the same minute and the same 3 decimals mean less than 150 m
    apart, and the grouping joins everything within 1 km. A duplicate therefore stops the build.
    """
    t = pd.to_datetime(start, utc=True).dt.strftime("%Y%m%dT%H%M")
    ids = pd.Series([f"{a}_{b:.3f}_{c:.3f}" for a, b, c in zip(t, latitude, longitude, strict=True)],
                    index=start.index, dtype=object)
    if ids.duplicated().any():
        raise ValueError(f"fire ids used twice: {sorted(set(ids[ids.duplicated()]))[:5]}")
    return ids


def id_survival(old: pd.DataFrame, new: pd.DataFrame, key: str) -> dict[str, int]:
    """What happens to the fire names `key` between two builds. Both tables hold detections; the same index is the
    same detection. Counted over the fires of `old` that still have a detection in `new`:
    kept = the name still points to that fire; moved = the name now points to another fire (a silent error);
    gone = the name does not exist any more."""
    both = old[[key]].join(new[[key]], rsuffix="_new", how="inner")
    kept = set(both.loc[both[key] == both[f"{key}_new"], key])
    rest = set(both[key]) - kept
    moved = rest & set(new[key])
    return {"fires": len(kept) + len(rest), "kept": len(kept), "moved": len(moved), "gone": len(rest) - len(moved)}
