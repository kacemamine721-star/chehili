"""ForeFire runs on observed fires (PLAN section 4.5): the reference run with one fuel everywhere.

A fire starts from the area seen at its first satellite pass and is run, with hourly ERA5-Land wind and SRTM terrain,
to each later pass; the simulated area is then compared with the area seen up to that pass and with the EFFIS outline.

ForeFire facts that shape this module (checked on 2026-12-09, D-051):
- one ForeFire instance per process: a second instance in the same process keeps the first one's state, so every fire
  runs in a fresh process;
- arrays are given as [1, 1, rows from south to north, columns from west to east];
- model RothermelAndrews2018 (upslope only); the model reads `windReductionFactor` but does not apply it, so the
  10 m wind is reduced to mid-flame height here, before it is given to ForeFire;
- layers are interpolated between the centres of their cells and give no value (the front stops) in the outer half
  cell: the wind layer has cells of `wind_cell_m`, so a front stops `wind_cell_m / 2` before the domain edge. Wind
  layers of 64 cells or more lost the front in tests (cause not found): `wind_cell_m` keeps them smaller.
Coordinates are metres in EPSG:32632; times are seconds after the first pass.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from chehili.spread.progression import pixel_boxes

log = logging.getLogger(__name__)


def ffmc_moisture(ffmc: float) -> float:
    """Fine dead fuel moisture (ratio) from the Fine Fuel Moisture Code (Van Wagner 1987, FFMC scale)."""
    return 147.2 * (101.0 - ffmc) / (59.5 + ffmc) / 100.0


def seen_by_pass(dets: pd.DataFrame, outline) -> list:
    """Cumulative area seen at each pass (union of the detected pixels, clipped to the outline), in pass order."""
    import shapely

    out, seen = [], None
    for _, g in dets.sort_values("acq_datetime").groupby("overpass", sort=True):
        u = shapely.union_all(pixel_boxes(g["x"].to_numpy(), g["y"].to_numpy(), g["scan"].to_numpy(),
                                          g["track"].to_numpy()))
        seen = u if seen is None else seen.union(u)
        out.append(seen.intersection(outline))
    return out


def fuel_table(cfg: dict, moisture: float) -> str:
    """ForeFire's Rothermel-Andrews table (Andrews 2018, shrubs SH1-SH9) with the dead fuel moisture of the run."""
    import pyforefire

    rows = pyforefire.RothermelAndrews2018FuelTable().split("\n")
    head = rows[0].split(";")
    if head[-1] != "mdOnDry1h_r":
        raise ValueError(f"unexpected ForeFire fuel table header: {rows[0]}")
    return "\n".join([rows[0], *[r.rsplit(";", 1)[0] + f";{moisture:.4f}" for r in rows[1:]]])


def front_nodes(polygon, spacing: float) -> np.ndarray:
    """Clockwise nodes (x, y) every `spacing` m along the exterior of a polygon (its convex hull if multipart)."""
    import shapely

    ring = shapely.geometry.polygon.orient(polygon.convex_hull, sign=-1.0).exterior
    d = np.arange(0.0, ring.length, spacing)
    return np.array([[p.x, p.y] for p in (ring.interpolate(x) for x in d)])


def burned(paths) -> object:
    """Area inside the simulated fronts (shapely), from pyforefire.helpers.printToPathe."""
    import shapely

    polys = [shapely.make_valid(shapely.Polygon(p.vertices)) for p in paths if len(p.vertices) >= 3]
    return shapely.union_all(polys) if polys else shapely.Polygon()


def overlap(sim, obs) -> dict:
    """Jaccard and Sørensen indices and the area ratio (simulated / observed)."""
    inter, union = sim.intersection(obs).area, sim.union(obs).area
    return {"jaccard": inter / union if union else np.nan,
            "sorensen": 2 * inter / (sim.area + obs.area) if sim.area + obs.area else np.nan,
            "area_ratio": sim.area / obs.area if obs.area else np.nan}


def run_fire(case: dict) -> list[dict]:
    """One ForeFire run; call it in a fresh process (see module docstring). Returns the simulated area (WKT) at each
    requested time."""
    import pyforefire
    import shapely
    from pyforefire.helpers import printToPathe

    p = case["params"]
    ff = pyforefire.ForeFire()
    ff["propagationModel"] = p["model"]
    ff["fuelsTable"] = case["fuel_table"]
    for k in ("spatialIncrement", "minimalPropagativeFrontDepth", "perimeterResolution", "relax", "minSpeed"):
        ff[k] = p[k]
    ff["bmapLayer"] = 1
    w, s, dx = case["west"], case["south"], case["res"]
    alt = case["altitude"]  # rows south to north
    lx, ly = alt.shape[1] * dx, alt.shape[0] * dx
    ff["SWx"], ff["SWy"], ff["Lx"], ff["Ly"] = w, s, lx, ly
    ff.execute(f"FireDomain[sw=({w},{s},0);ne=({w + lx},{s + ly},0);t=0.]")
    ff.addLayer("propagation", p["model"], "propagationModel")
    fuel = np.where(case["land"], float(p["fuel_index"]), 0.0)  # 0: not in the table, does not burn
    ff.addIndexLayer("table", "fuel", w, s, 0, lx, ly, 0, fuel[None, None])
    mx, my = (int(np.ceil(v / p["wind_cell_m"])) for v in (lx, ly))
    if max(mx, my) >= 64:
        raise ValueError(f"wind layer of {mx} x {my} cells: ForeFire loses the front from 64 (raise wind_cell_m)")
    unit = np.zeros((2, 2, my, mx))  # uniform wind: u and v of each trigger, everywhere
    unit[0, 0], unit[1, 1] = 1, 1
    ff.addScalarLayer("windScalDir", "windU", w, s, 0, lx, ly, 0, unit[0:1])
    ff.addScalarLayer("windScalDir", "windV", w, s, 0, lx, ly, 0, unit[1:2])
    ff.addScalarLayer("data", "altitude", w, s, 0, lx, ly, 0, alt[None, None].astype(float))

    ff.execute("    FireFront[id=2;domain=0;t=0]")  # the indentation tells ForeFire which front a node belongs to
    nodes = case["start_nodes"]
    c = nodes.mean(axis=0)
    for i, (x, y) in enumerate(nodes):
        n = np.array([x, y]) - c
        vx, vy = 0.1 * n / (np.hypot(*n) or 1.0)
        ff.execute(f"        FireNode[domain=0;id={2 * i + 4};fdepth={p['minimalPropagativeFrontDepth']};kappa=0;"
                   f"loc=({x},{y},0);vel=({vx},{vy},0);t=0;state=init;frontId=2]")

    wind, out, now = case["wind"], [], 0.0  # wind: seconds, u, v (mid-flame, m/s), sorted
    events = sorted(set(wind["t"]) | set(case["times"]))
    for t in events:
        if t > now:
            ff.execute(f"step[dt={t - now}]")
            now = t
        if t in case["times"]:
            paths = printToPathe(ff.execute("print[]"))
            if not paths:
                raise RuntimeError(f"ForeFire lost the front at t = {t:.0f} s")
            out.append({"t": t, "wkt": shapely.to_wkt(burned(paths))})
        k = np.searchsorted(wind["t"], t, side="right") - 1
        if k >= 0:
            ff.execute(f"trigger[wind;loc=(0.,0.,0.);vel=({wind['u'][k]},{wind['v'][k]},0);t={now}]")
    return out


def hourly_wind(lon: float, lat: float, start: pd.Timestamp, end: pd.Timestamp, dataset: str) -> pd.DataFrame:
    """ERA5-Land 10 m wind (m/s) every hour at one point, from the hour before `start` to the hour after `end`."""
    import ee

    t0, t1 = start.floor("h") - pd.Timedelta(hours=1), end.ceil("h") + pd.Timedelta(hours=1)
    col = (ee.ImageCollection(dataset).filterDate(t0.isoformat(), t1.isoformat())
           .select(["u_component_of_wind_10m", "v_component_of_wind_10m"]))
    rows = col.getRegion(ee.Geometry.Point([lon, lat]), 11132).getInfo()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.rename(columns={"u_component_of_wind_10m": "u10", "v_component_of_wind_10m": "v10"})
    df = df[["time", "u10", "v10"]].sort_values("time", ignore_index=True)
    expected = int((t1 - t0) / pd.Timedelta(hours=1))
    if len(df) < expected or df[["u10", "v10"]].isna().any(axis=None):
        raise ValueError(f"ERA5-Land wind incomplete at ({lon:.3f}, {lat:.3f}): {len(df)} of {expected} hours")
    return df


def dem(west: float, south: float, width: int, height: int, res: float, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """(elevation in m, land) on a north-up EPSG:32632 grid, rows from south to north (ForeFire order).
    SRTM has no value over the sea: those cells are returned as not land (the caller makes them unburnable at 0 m)."""
    import ee

    img = ee.Image(dataset).select("elevation").toFloat().unmask(-9999)
    arr = ee.data.computePixels({
        "expression": img, "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": width, "height": height},
                 "affineTransform": {"scaleX": res, "shearX": 0, "translateX": west,
                                     "shearY": 0, "scaleY": -res, "translateY": south + height * res},
                 "crsCode": "EPSG:32632"}})
    a = np.asarray(arr["elevation"], dtype="float64")[::-1]
    land = a > -9999
    return np.where(land, a, 0.0), land
