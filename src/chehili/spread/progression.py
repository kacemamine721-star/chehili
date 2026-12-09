"""Observed fire progressions: which past fires are seen often enough to test a spread model (plan B1).

For every EFFIS final perimeter, the VIIRS detections inside it are grouped by satellite overpass. The
cumulative union of the detected pixels, clipped to the perimeter, shows how the fire grew between overpasses.

Limits, kept in the outputs: a VIIRS pixel is 375 m or wider (its `scan` x `track` size is used, drawn north-up,
not along the orbit); only burning ground is detected, so the union is a lower bound of the burned area; an
overpass without detections (cloud, smoke, no fire) leaves no row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WILDLAND = ["lc_broadleaf_pct", "lc_conifer_pct", "lc_mixed_pct", "lc_sclerophyllous_pct",
            "lc_transitional_pct", "lc_other_natural_pct"]


def overpass_id(t: pd.Series, satellite: pd.Series, gap_min: float) -> np.ndarray:
    """Integer id per row, in time order: same satellite and less than `gap_min` between successive rows."""
    d = pd.DataFrame({"t": pd.to_datetime(t, utc=True).to_numpy(), "s": satellite.to_numpy()})
    o = d.sort_values(["s", "t"])
    new = (o["s"] != o["s"].shift()) | (o["t"].diff() > pd.Timedelta(minutes=gap_min))
    o["k"] = new.cumsum()
    first = o.groupby("k")["t"].min().sort_values()
    rank = pd.Series(np.arange(len(first)), index=first.index)
    return o["k"].map(rank).sort_index().to_numpy()


def pixel_boxes(x: np.ndarray, y: np.ndarray, scan_km: np.ndarray, track_km: np.ndarray) -> np.ndarray:
    """North-up rectangles of the detected pixels (metres, grid CRS)."""
    import shapely

    hx, hy = np.asarray(scan_km) * 500.0, np.asarray(track_km) * 500.0
    return shapely.box(x - hx, y - hy, x + hx, y + hy)


def with_overpass(hot: pd.DataFrame, gap_min: float) -> pd.DataFrame:
    """Copy of `hot` with the pass number of each detection (0 = first pass of this fire)."""
    h = hot.reset_index(drop=True)
    return h.assign(overpass=overpass_id(h["acq_datetime"], h["satellite"], gap_min))


def progression(perimeter, hot: pd.DataFrame, gap_min: float) -> pd.DataFrame:
    """One row per overpass: time (UTC), satellite, detections, FRP and the cumulative detected area inside the
    perimeter (ha). `hot` needs x, y, scan, track, frp, satellite, acq_datetime."""
    import shapely

    h = with_overpass(hot, gap_min)
    seen, rows, area = None, [], 0.0
    for k, g in h.groupby("overpass"):
        u = shapely.union_all(pixel_boxes(g["x"], g["y"], g["scan"], g["track"]))
        seen = u if seen is None else seen.union(u)
        total = seen.intersection(perimeter).area / 1e4
        rows.append({"overpass": int(k), "time_utc": g["acq_datetime"].min(), "satellite": g["satellite"].iloc[0],
                     "n_detections": len(g), "frp_mw": float(g["frp"].sum()), "seen_ha": total,
                     "new_ha": total - area})
        area = total
    return pd.DataFrame(rows)


def quality(steps: pd.DataFrame, perimeter_ha: float, cfg: dict) -> dict:
    """Summary of one progression and its tier: A (usable for growth between overpasses), B (a few steps),
    C (final perimeter only). Thresholds in configs/spread.yaml."""
    growth = int((steps["new_ha"] >= cfg["growth_share"] * perimeter_ha).sum())
    seen = float(steps["seen_ha"].iloc[-1] / perimeter_ha)
    tier = "C"
    for t in ("B", "A"):
        if growth >= cfg["tiers"][t]["growth_steps"] and seen >= cfg["tiers"][t]["seen_share"]:
            tier = t
    span = steps["time_utc"].iloc[-1] - steps["time_utc"].iloc[0]
    return {"n_overpasses": len(steps), "growth_steps": growth, "seen_share": seen,
            "n_detections": int(steps["n_detections"].sum()), "first_seen_utc": steps["time_utc"].iloc[0],
            "observed_hours": span.total_seconds() / 3600, "satellites": ",".join(sorted(set(steps["satellite"]))),
            "tier": tier}


def build(ba, hot: pd.DataFrame, cfg: dict, test_years: list[int]) -> tuple:
    """(fires GeoDataFrame, steps DataFrame, detections DataFrame) for the perimeters of `ba` that pass the size /
    wildland rule. `detections` holds the rows of `hot` behind each fire's steps, with `effis_id` and `overpass`, so the
    steps can be redrawn from them; a detection near two fires appears once per fire.

    The role is set by the year alone (test years are never used for calibration)."""
    import geopandas as gpd

    ba = ba.copy()
    ba["wildland_pct"] = ba[WILDLAND].sum(axis=1, min_count=1)
    ba = ba[(ba["area_ha"] >= cfg["min_area_ha"]) & (ba["wildland_pct"] >= cfg["min_wildland_pct"])]
    pts = gpd.GeoSeries(gpd.points_from_xy(hot["x"], hot["y"]), crs=ba.crs)
    day = pd.to_datetime(hot["acq_datetime"], utc=True).dt.tz_localize(None).dt.normalize()
    tree = pts.sindex
    fires, steps, dets = [], [], []
    for r in ba.itertuples():
        near = tree.query(r.geometry.buffer(cfg["buffer_m"]), predicate="intersects")
        d = day.iloc[near]
        ok = (d >= r.fire_date - pd.Timedelta(days=cfg["days_before"])) & (
            d <= r.final_date + pd.Timedelta(days=cfg["days_after"]))
        h = hot.iloc[near[ok.to_numpy()]]
        row = {"effis_id": r.effis_id, "country": r.country, "fire_date": r.fire_date, "final_date": r.final_date,
               "area_ha": r.area_ha, "wildland_pct": r.wildland_pct,
               "role": "test" if r.fire_date.year in test_years else "calibration", "geometry": r.geometry}
        if h.empty:
            fires.append({**row, "n_overpasses": 0, "growth_steps": 0, "seen_share": 0.0, "n_detections": 0,
                          "tier": "C"})
            continue
        s = progression(r.geometry, h, cfg["overpass_gap_min"])
        fires.append({**row, **quality(s, r.geometry.area / 1e4, cfg)})
        steps.append(s.assign(effis_id=r.effis_id))
        dets.append(with_overpass(h, cfg["overpass_gap_min"]).assign(effis_id=r.effis_id))
    if not fires:
        raise ValueError("no perimeter passes the progression rule")
    out = gpd.GeoDataFrame(fires, crs=ba.crs)
    return (out.sort_values("fire_date", ignore_index=True), pd.concat(steps, ignore_index=True),
            pd.concat(dets, ignore_index=True))
