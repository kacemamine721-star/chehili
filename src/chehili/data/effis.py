"""EFFIS burnt-area perimeters (Copernicus EMS, JRC): download from the public WFS and check them against VIIRS.

The EFFIS rapid damage assessment maps burnt areas from MODIS / VIIRS / Sentinel-2 imagery; each polygon carries a
fire date, a final (last mapped) date, an area in hectares and land-cover fractions. The public WFS serves
2016 onward; earlier years are only on request. Polygons are used for validation (final perimeters), never as
training labels of the susceptibility model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

LC_COLUMNS = {
    "BROADLEA": "lc_broadleaf_pct",
    "CONIFER": "lc_conifer_pct",
    "MIXED": "lc_mixed_pct",
    "SCLEROPH": "lc_sclerophyllous_pct",
    "TRANSIT": "lc_transitional_pct",
    "OTHERNATLC": "lc_other_natural_pct",
    "AGRIAREAS": "lc_agriculture_pct",
    "ARTIFSURF": "lc_artificial_pct",
    "OTHERLC": "lc_other_pct",
}


def download_burnt_areas(wfs: str, layer: str, bbox_lonlat: tuple[float, float, float, float], out: Path) -> int:
    """GetFeature (WFS 1.1.0, GeoJSON) for `layer` inside (lon_min, lat_min, lon_max, lat_max) -> `out`.

    Raises if the service does not answer with a non-empty FeatureCollection. Returns the feature count.
    """
    lon0, lat0, lon1, lat1 = bbox_lonlat
    params = {
        "service": "WFS",
        "version": "1.1.0",
        "request": "GetFeature",
        "typename": layer,
        # WFS 1.1.0 + URN CRS = latitude first
        "bbox": f"{lat0},{lon0},{lat1},{lon1},urn:ogc:def:crs:EPSG::4326",
        "outputformat": "application/json; subtype=geojson",
    }
    r = requests.get(wfs, params=params, timeout=600, headers={"User-Agent": "tn-wildfire"})
    r.raise_for_status()
    try:
        d = r.json()
    except ValueError as e:
        raise RuntimeError(f"EFFIS WFS did not return GeoJSON: {r.text[:300]}") from e
    if d.get("type") != "FeatureCollection" or not d.get("features"):
        raise RuntimeError(f"EFFIS WFS returned no features for {layer} in {bbox_lonlat}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d), encoding="utf-8")
    log.info("EFFIS %s: %d polygons -> %s", layer, len(d["features"]), out)
    return len(d["features"])


# EFFIS data-request delivery (wildfire database export, EPSG:3035) -> WFS column names
REQUEST_COLUMNS = {
    "broadleaved_forest_percent": "lc_broadleaf_pct",
    "coniferous_forest_percent": "lc_conifer_pct",
    "mixed_forest_percent": "lc_mixed_pct",
    "sclerophillous_vegetation_percent": "lc_sclerophyllous_pct",
    "transitional_vegetation_percent": "lc_transitional_pct",
    "other_natural_percent": "lc_other_natural_pct",
    "agriculture_percent": "lc_agriculture_pct",
    "artificial_percent": "lc_artificial_pct",
    "other_percent": "lc_other_pct",
}


def _naive_day(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, format="mixed", utc=True)
    return t.dt.tz_localize(None).dt.normalize()


def load_burnt_areas(path: Path, crs: str, source: str = "wfs"):
    """GeoJSON -> GeoDataFrame in `crs` with typed columns (dates naive, area_ha float, lc_* in %).

    Reads both the public WFS layer (`FIREDATE`, `COUNTRY`, ...) and the data-request export (`initialdate`,
    `iso2`, `map_source`, EPSG:3035). `source` labels the origin; `map_source` keeps EFFIS's own mapping
    source (`modis` = rapid damage assessment, `mcd64` = derived from NASA MCD64A1).
    """
    import geopandas as gpd

    g = gpd.read_file(path)
    if g.crs is None:
        g = g.set_crs("EPSG:4326")
    if "FIREDATE" in g.columns:
        cols = {
            "effis_id": g["id"].astype(str),
            "country": g["COUNTRY"].astype(str),
            "province": g["PROVINCE"].astype(str),
            "fire_date": _naive_day(g["FIREDATE"]),
            "final_date": _naive_day(g["FINALDATE"]),
            "area_ha": pd.to_numeric(g["AREA_HA"], errors="coerce"),
            "map_source": "wfs",
            **{v: pd.to_numeric(g[k], errors="coerce") for k, v in LC_COLUMNS.items()},
        }
    elif "initialdate" in g.columns:
        cols = {
            "effis_id": g["id"].astype(str),
            "country": g["iso2"].astype(str),
            "province": g["admlvl1"].astype(str),
            "fire_date": _naive_day(g["initialdate"]),
            "final_date": _naive_day(g["finaldate"]),
            "area_ha": pd.to_numeric(g["area_ha"], errors="coerce"),
            "map_source": g["map_source"].astype(str),
            **{v: pd.to_numeric(g[k], errors="coerce") for k, v in REQUEST_COLUMNS.items()},
        }
    else:
        raise ValueError(f"{path}: unknown EFFIS schema, columns {list(g.columns)}")
    out = gpd.GeoDataFrame({**cols, "source": source}, geometry=g.geometry, crs=g.crs).to_crs(crs)
    out["year"] = out["fire_date"].dt.year
    out["geom_area_ha"] = out.geometry.area / 1e4
    return out


def match_hotspots(ba, hot: pd.DataFrame, buffer_m: float, tol_days: int) -> pd.DataFrame:
    """Per polygon: S-NPP hotspots inside the polygon buffered by `buffer_m` with a date in
    [fire_date - tol, final_date + tol]. Returns n_hotspots, first_hotspot (date) and offset_days
    (first hotspot - fire_date). `hot` needs x, y (same CRS as `ba`) and acq_datetime."""
    import geopandas as gpd

    pts = gpd.GeoDataFrame(
        {"t": pd.to_datetime(hot["acq_datetime"]).dt.tz_localize(None).dt.normalize()},
        geometry=gpd.points_from_xy(hot["x"], hot["y"]),
        crs=ba.crs,
    )
    buf = gpd.GeoDataFrame({"i": np.arange(len(ba))}, geometry=ba.geometry.buffer(buffer_m), crs=ba.crs)
    j = gpd.sjoin(pts, buf, predicate="within", how="inner")
    tol = pd.Timedelta(days=tol_days)
    lo = ba["fire_date"].to_numpy()[j["i"].to_numpy()] - tol
    hi = ba["final_date"].to_numpy()[j["i"].to_numpy()] + tol
    j = j[(j["t"].to_numpy() >= lo) & (j["t"].to_numpy() <= hi)]
    agg = j.groupby("i").agg(n_hotspots=("t", "size"), first_hotspot=("t", "min"))
    res = pd.DataFrame(index=np.arange(len(ba))).join(agg)
    res["n_hotspots"] = res["n_hotspots"].fillna(0).astype(int)
    res["offset_days"] = (res["first_hotspot"] - ba["fire_date"].to_numpy()).dt.days
    return res


def burned_overlap(ba, grid, burned_path, months: list[int]) -> pd.DataFrame:
    """Share of each polygon's grid cells flagged burned by a monthly burned-area product (MCD64A1 / VNP64A1)
    in the fire month or the next one. Cells: centres inside the polygon (all touched if none).
    NaN when the month is outside `months` or the year's raster is missing."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds

    cache: dict[int, tuple] = {}
    share, ncell = np.full(len(ba), np.nan), np.zeros(len(ba), int)
    for i, (geom, d) in enumerate(zip(ba.geometry, ba["fire_date"], strict=True)):
        ms = [m for m in (d.month, d.month + 1) if m in months]
        p = burned_path(d.year)
        if not ms or not p.exists():
            continue
        if d.year not in cache:
            with rasterio.open(p) as r:
                cache[d.year] = (r.read(), list(r.descriptions))
        arr, names = cache[d.year]
        bands = [names.index(f"ba_{m:02d}") for m in ms if f"ba_{m:02d}" in names]
        if not bands:
            continue
        w = from_bounds(*geom.bounds, transform=grid.transform).round_offsets().round_lengths()
        w = Window(w.col_off, w.row_off, max(int(w.width), 1) + 1, max(int(w.height), 1) + 1)
        r0, c0 = int(w.row_off), int(w.col_off)
        if r0 >= grid.height or c0 >= grid.width or r0 + w.height <= 0 or c0 + w.width <= 0:
            continue
        r0c, c0c = max(r0, 0), max(c0, 0)
        h, wd = min(r0 + int(w.height), grid.height) - r0c, min(c0 + int(w.width), grid.width) - c0c
        tr = rasterio.windows.transform(Window(c0c, r0c, wd, h), grid.transform)
        m = rasterize([(geom, 1)], out_shape=(h, wd), transform=tr, fill=0, dtype="uint8").astype(bool)
        if not m.any():
            m = rasterize([(geom, 1)], out_shape=(h, wd), transform=tr, fill=0, dtype="uint8",
                          all_touched=True).astype(bool)
        if not m.any():
            continue
        sub = np.nan_to_num(arr[bands][:, r0c : r0c + h, c0c : c0c + wd]) > 0
        ncell[i] = int(m.sum())
        share[i] = float(sub.any(axis=0)[m].mean())
    return pd.DataFrame({"burned_cells": ncell, "burned_share": share})


def event_recall(events: pd.DataFrame, ba, dist_m: float, tol_days: int) -> pd.Series:
    """For each VIIRS event: True when its first detection lies within `dist_m` of an EFFIS polygon whose
    [fire_date - tol, final_date + tol] contains the event start."""
    import geopandas as gpd

    ev = gpd.GeoDataFrame(
        {"t": pd.to_datetime(events["start"]).dt.tz_localize(None).dt.normalize().to_numpy()},
        geometry=gpd.points_from_xy(events["x"], events["y"]),
        crs=ba.crs,
        index=events.index,
    )
    buf = gpd.GeoDataFrame({"i": np.arange(len(ba))}, geometry=ba.geometry.buffer(dist_m), crs=ba.crs)
    j = gpd.sjoin(ev, buf, predicate="within", how="inner")
    tol = pd.Timedelta(days=tol_days)
    lo = ba["fire_date"].to_numpy()[j["i"].to_numpy()] - tol
    hi = ba["final_date"].to_numpy()[j["i"].to_numpy()] + tol
    ok = j[(j["t"].to_numpy() >= lo) & (j["t"].to_numpy() <= hi)]
    return pd.Series(events.index.isin(ok.index.unique()), index=events.index)


def size_class(area_ha: pd.Series, edges: list[float]) -> pd.Series:
    labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:], strict=True)] + [f">={edges[-1]:g}"]
    return pd.cut(area_ha, [*edges, np.inf], labels=labels, right=False).astype(str)
