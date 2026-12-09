"""ForeFire runs on observed fires (PLAN section 4.5): the reference run with one fuel everywhere.

A fire starts from the area seen at its first satellite pass and is run to each later pass with hourly ERA5-Land wind,
dead fuel moisture hour by hour (hourly FFMC), GEM-15 terrain and the unburnable land of the land-cover map of the year
before the fire. The simulated area is then compared with the area seen up to each pass and with the EFFIS outline.

ForeFire facts that shape this module (checked on 2026-12-09, D-051):
- one ForeFire instance per process: a second instance in the same process keeps the first one's state, so every fire
  runs in a fresh process;
- arrays are given as [1, 1, rows from south to north, columns from west to east];
- model RothermelAndrews2018 (upslope only); the model reads `windReductionFactor` but does not apply it, so the
  10 m wind is reduced to mid-flame height here, before it is given to ForeFire;
- moisture is a column of the fuel table, not a layer: the table holds the fuel at moisture steps and the fuel layer is
  replaced every hour (tested: the spread rate follows the new layer);
- layers are interpolated between the centres of their cells and give no value (the front stops) in the outer half
  cell: the wind layer has cells of `wind_cell_m`, so a front stops `wind_cell_m / 2` before the domain edge. Wind
  layers of 64 cells or more lost the front in tests (cause not found): big domains get larger cells (`wind_cell`).
Coordinates are metres in EPSG:32632; times are seconds after the first pass.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from chehili.spread.progression import pixel_boxes

log = logging.getLogger(__name__)
FFMC_M = 147.27723  # FFMC moisture scale of the hourly FFMC (Van Wagner 1977)


def ffmc_moisture(ffmc):
    """Fine dead fuel moisture (ratio) from the Fine Fuel Moisture Code."""
    return FFMC_M * (101.0 - np.asarray(ffmc, float)) / (59.5 + np.asarray(ffmc, float)) / 100.0


def hourly_ffmc(ffmc0: float, temp_c, rh_pct, wind_kmh, rain_mm) -> np.ndarray:
    """Hourly Fine Fuel Moisture Code (Van Wagner 1977, as in the cffdrs `hffmc`), one value after each hour.
    `ffmc0` is the code before the first hour; the arrays are the weather of each hour."""
    out, mo = [], FFMC_M * (101.0 - ffmc0) / (59.5 + ffmc0)
    for t, rh, w, r in zip(temp_c, rh_pct, wind_kmh, rain_mm, strict=True):
        h = min(max(float(rh), 0.0), 100.0)
        if r > 0:
            mr = mo + 42.5 * r * np.exp(-100.0 / (251.0 - mo)) * (1.0 - np.exp(-6.93 / r))
            if mo > 150:
                mr += 0.0015 * (mo - 150.0) ** 2 * r**0.5
            mo = min(mr, 250.0)
        ed = 0.942 * h**0.679 + 11.0 * np.exp((h - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * h))
        ew = 0.618 * h**0.753 + 10.0 * np.exp((h - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * h))
        if mo > ed:  # drying
            k = (0.424 * (1 - (h / 100) ** 1.7) + 0.0694 * w**0.5 * (1 - (h / 100) ** 8)) * 0.0579 * np.exp(0.0365 * t)
            m = ed + (mo - ed) * np.exp(-2.303 * k)
        elif mo < ew:  # wetting
            k = (0.424 * (1 - ((100 - h) / 100) ** 1.7) + 0.0694 * w**0.5 * (1 - ((100 - h) / 100) ** 8)) \
                * 0.0579 * np.exp(0.0365 * t)
            m = ew - (ew - mo) * np.exp(-2.303 * k)
        else:
            m = mo
        mo = m
        out.append(59.5 * (250.0 - m) / (FFMC_M + m))
    return np.array(out)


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


def fuel_table(fuel_index: int, step: float) -> tuple[str, np.ndarray]:
    """ForeFire's Rothermel-Andrews table (Andrews 2018, shrubs SH1-SH9) reduced to one fuel, repeated at dead fuel
    moistures 0, step, 2 step, ... up to its moisture of extinction (index i + 1 = moisture i * step; at and above the
    extinction the fuel does not burn). Returns (table, moistures)."""
    import pyforefire

    rows = pyforefire.RothermelAndrews2018FuelTable().split("\n")
    head = rows[0].split(";")
    if head[0] != "Index" or head[-1] != "mdOnDry1h_r":
        raise ValueError(f"unexpected ForeFire fuel table header: {rows[0]}")
    row = next(r.split(";") for r in rows[1:] if r.split(";")[0] == str(fuel_index))
    extinction = float(row[head.index("Dme_pc")]) / 100.0
    moist = np.arange(0.0, extinction + step / 2, step)
    lines = [rows[0], *[";".join([str(i + 1), *row[1:-1], f"{m:.4f}"]) for i, m in enumerate(moist)]]
    return "\n".join(lines), moist


def wind_cell(width_m: float, height_m: float, smallest_m: float) -> float:
    """Wind layer cell (m): `smallest_m`, or larger for big domains so that the layer stays under 64 cells a side."""
    return max(smallest_m, float(np.ceil(max(width_m, height_m) / 63.0)))


def moisture_index(moisture: float, moistures: np.ndarray) -> int:
    """Fuel index of the nearest moisture step (1-based, as in `fuel_table`)."""
    return int(np.argmin(np.abs(moistures - moisture))) + 1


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
    requested time. `case["hours"]`: t (s), u, v (mid-flame wind, m/s) and fuel (index of the hour's moisture)."""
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
    alt, burnable = case["altitude"], case["burnable"]  # rows south to north
    lx, ly = alt.shape[1] * dx, alt.shape[0] * dx
    ff["SWx"], ff["SWy"], ff["Lx"], ff["Ly"] = w, s, lx, ly
    ff.execute(f"FireDomain[sw=({w},{s},0);ne=({w + lx},{s + ly},0);t=0.]")
    ff.addLayer("propagation", p["model"], "propagationModel")
    hours = case["hours"]

    def set_fuel(index: int) -> None:  # 0 is not in the table: does not burn
        ff.addIndexLayer("table", "fuel", w, s, 0, lx, ly, 0, np.where(burnable, float(index), 0.0)[None, None])

    fuel_now = int(hours["fuel"][0])
    set_fuel(fuel_now)
    cell = wind_cell(lx, ly, p["wind_cell_m"])
    mx, my = (int(np.ceil(v / cell)) for v in (lx, ly))
    if max(mx, my) >= 64:
        raise ValueError(f"wind layer of {mx} x {my} cells: ForeFire loses the front from 64")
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

    out, now = [], 0.0
    for t in sorted(set(hours["t"][hours["t"] > 0]) | set(case["times"])):
        k = np.searchsorted(hours["t"], now, side="right") - 1  # the hour that holds `now`
        if int(hours["fuel"][k]) != fuel_now:
            fuel_now = int(hours["fuel"][k])
            set_fuel(fuel_now)
        ff.execute(f"trigger[wind;loc=(0.,0.,0.);vel=({hours['u'][k]},{hours['v'][k]},0);t={now}]")
        ff.execute(f"step[dt={t - now}]")
        now = t
        if t in case["times"]:
            paths = printToPathe(ff.execute("print[]"))
            if not paths:
                raise RuntimeError(f"ForeFire lost the front at t = {t:.0f} s")
            out.append({"t": t, "wkt": shapely.to_wkt(burned(paths))})
    return out


def hourly_weather(lon: float, lat: float, start: pd.Timestamp, end: pd.Timestamp, dataset: str) -> pd.DataFrame:
    """ERA5-Land every hour at one point from `start` (a whole hour) to the hour after `end`: 10 m wind parts (m/s),
    temperature (degC), relative humidity (%) and the rain of the hour before (mm). ERA5-Land rain accumulates from
    00 UTC; the value stamped 01 UTC is the first hour of the day."""
    import ee

    from chehili.danger.weather import relative_humidity

    t0, t1 = start - pd.Timedelta(hours=1), end.ceil("h") + pd.Timedelta(hours=1)
    bands = ["u_component_of_wind_10m", "v_component_of_wind_10m", "temperature_2m", "dewpoint_temperature_2m",
             "total_precipitation"]
    col = ee.ImageCollection(dataset).filterDate(t0.isoformat(), (t1 + pd.Timedelta(minutes=1)).isoformat())
    rows = col.select(bands).getRegion(ee.Geometry.Point([lon, lat]), 11132).getInfo()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.sort_values("time", ignore_index=True)
    expected = int((t1 - t0) / pd.Timedelta(hours=1)) + 1
    if len(df) != expected or df[bands].isna().any(axis=None):
        raise ValueError(f"ERA5-Land hours incomplete at ({lon:.3f}, {lat:.3f}): {len(df)} of {expected}")
    rain = hourly_rain(df["time"], df["total_precipitation"].to_numpy())
    t_c, td_c = df["temperature_2m"] - 273.15, df["dewpoint_temperature_2m"] - 273.15
    out = pd.DataFrame({"time": df["time"], "u10": df["u_component_of_wind_10m"],
                        "v10": df["v_component_of_wind_10m"], "t2m_c": t_c,
                        "rh_pct": relative_humidity(t_c.to_numpy(), td_c.to_numpy()),
                        "rain_mm": rain})
    return out.iloc[1:].reset_index(drop=True)  # the first hour only served the rain difference


def hourly_rain(time: pd.Series, total_precipitation_m: np.ndarray) -> np.ndarray:
    """Rain of the hour before each time (mm) from ERA5-Land `total_precipitation` (m), which accumulates from 00 UTC:
    the value stamped 01 UTC is the first hour of the day, the one stamped 00 UTC the whole previous day. The first
    row has no previous value (NaN) unless it is stamped 01 UTC."""
    tp = np.asarray(total_precipitation_m, float) * 1000
    rain = np.where(pd.DatetimeIndex(time).hour == 1, tp, tp - np.r_[np.nan, tp[:-1]])
    if np.nanmin(rain) < -0.05:
        raise ValueError(f"negative hourly rain {np.nanmin(rain):.3f} mm")
    return np.maximum(rain, 0.0)


def _pixels(img, band: str, west: float, south: float, width: int, height: int, res: float) -> np.ndarray:
    """One band on a north-up EPSG:32632 grid, rows from south to north (ForeFire order)."""
    import ee

    arr = ee.data.computePixels({
        "expression": img, "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": width, "height": height},
                 "affineTransform": {"scaleX": res, "shearX": 0, "translateX": west,
                                     "shearY": 0, "scaleY": -res, "translateY": south + height * res},
                 "crsCode": "EPSG:32632"}})
    return np.asarray(arr[band])[::-1]


def terrain(west: float, south: float, width: int, height: int, res: float, collection: str,
            fallback: str) -> tuple[np.ndarray, np.ndarray]:
    """(terrain height in m, from_fallback): GEM-15 `dtm` (mosaic of its tiles), and where GEM-15 has no value (sea,
    some wetlands and land patches) the SRTM `elevation` resampled bilinearly (PLAN 4.3). Fails if both are missing."""
    import ee

    box = ee.Geometry.Rectangle([west, south, west + width * res, south + height * res], "EPSG:32632", False)
    gem = ee.ImageCollection(collection).filterBounds(box).select("dtm").mosaic().toFloat()
    srtm = ee.Image(fallback).select("elevation").toFloat().resample("bilinear")
    img = ee.Image.cat(gem.unmask(-9999).rename("dtm"), srtm.unmask(-9999).rename("srtm"))
    g = _pixels(img.select("dtm"), "dtm", west, south, width, height, res).astype("float64")
    f = _pixels(img.select("srtm"), "srtm", west, south, width, height, res).astype("float64")
    gap = g == -9999
    if (gap & (f == -9999)).any():
        raise ValueError(f"no terrain (GEM-15 nor SRTM) on {(gap & (f == -9999)).sum()} cells")
    return np.where(gap, f, g), gap


def landcover(west: float, south: float, width: int, height: int, res: float, collection: str, year: int):
    """GLC_FCS30D class of `year` (nearest cell; 0 where the map has no value, e.g. open sea)."""
    import ee

    if not 2000 <= year <= 2022:
        raise ValueError(f"GLC_FCS30D annual maps cover 2000-2022, not {year}")
    col = ee.ImageCollection(collection)
    img = col.mosaic().select(f"b{year - 1999}").setDefaultProjection(col.first().projection()).unmask(0).toInt()
    return _pixels(img, f"b{year - 1999}", west, south, width, height, res).astype(int)
