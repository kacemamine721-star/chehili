"""Real data for the brand pictures and the UI preview, from the pipeline's files (run in the project image).

- assets/build/forest_2km.json: forest share per 2 km block (banner);
- assets/ui/replay-data.js: one observed fire (perimeter, VIIRS pixels per overpass), terrain shade and the
  susceptibility classes of the fire's month. Nothing is simulated or typed by hand.

Usage: export_data.py <effis_id>
"""

import base64
import io
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from scipy.ndimage import zoom

from chehili.cli import _firms_files
from chehili.data import firms as fm
from chehili.geo.grid import Grid, read_raster
from chehili.geo.regions import load_governorates
from chehili.maps.predict import classify
from chehili.settings import get_settings, load_config
from chehili.spread import progression as pg

ASSETS = Path("/app/assets")
HALF_W, HALF_H = 52, 36  # window half size in 250 m cells
data = get_settings().data_dir
grid = Grid.from_config(load_config("region"))
st, names = read_raster(data / "cube" / "static_250m.tif", grid)
mask = np.load(data / "interim" / "susceptibility" / "forest_mask.npy")
aoi = st[names.index("aoi")] > 0.5


def blocks(a, k=8):
    h, w = (s // k * k for s in a.shape)
    return a[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


(ASSETS / "build" / "forest_2km.json").write_text(json.dumps(
    {"forest_share": np.where(blocks(aoi.astype(float)) > 0.3, blocks(mask.astype(float)), -1).round(2).tolist()}))

cfg = load_config("spread")["progression"]
fires = gpd.read_parquet(data / "interim" / "progression_fires.parquet").set_index("effis_id")
fire = fires.loc[sys.argv[1]]
cx, cy = fire.geometry.envelope.centroid.coords[0]
(r,), (c,) = grid.rowcol(np.array([cx]), np.array([cy]))
win = np.s_[r - HALF_H:r + HALF_H, c - HALF_W:c + HALF_W]
x0, y0 = grid.x0 + (c - HALF_W) * grid.cell, grid.y0 - (r - HALF_H) * grid.cell


def px(x, y):  # map metres -> window cells
    return [round((x - x0) / grid.cell, 2), round((y0 - y) / grid.cell, 2)]


def rings(geom):
    polys = getattr(geom, "geoms", [geom])
    return [[px(*p[:2]) for p in ring.coords] for g in polys if g.geom_type == "Polygon"
            for ring in (g.exterior, *g.interiors)]


# terrain shade (0 dark .. 1 light), light from the north-west, SRTM 250 m means
z = zoom(np.nan_to_num(st[names.index("elevation")][win]), 6, order=3)
gy, gx = np.gradient(z, grid.cell / 6)
slope, aspect = np.arctan(2.5 * np.hypot(gx, gy)), np.arctan2(-gx, gy)
sun, alt = np.radians(315), np.radians(45)
shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(sun - aspect)
dark = np.clip((np.sin(alt) - shade) * 1.6 + 0.12, 0, 0.85)
buf = io.BytesIO()
mpimg.imsave(buf, np.dstack([np.zeros((*dark.shape, 3)), dark]), format="png")

# five equal groups of the region's forest cells for that month (rank inside the month, not the season breaks)
ym = fire.fire_date
risk, _ = read_raster(data / "maps" / "susceptibility" / f"risk_rf_{ym:%Y_%m}.tif", grid)
breaks = np.nanquantile(risk[0][mask], [0.2, 0.4, 0.6, 0.8]).tolist()
cls = classify(risk[0], breaks)[win]
cls = np.where(mask[win], cls, 0).astype(int)

hot = fm.filter_hotspots(fm.load_hotspots(_firms_files(cfg["firms_files"])))
hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
day = hot["acq_datetime"].dt.tz_localize(None).dt.normalize()
near = gpd.GeoSeries(gpd.points_from_xy(hot["x"], hot["y"]), crs=fires.crs).intersects(
    fire.geometry.buffer(cfg["buffer_m"]))
hot = hot[near.to_numpy() & (day >= fire.fire_date - pd.Timedelta(days=cfg["days_before"])).to_numpy()
          & (day <= fire.final_date + pd.Timedelta(days=cfg["days_after"])).to_numpy()].reset_index(drop=True)
hot["overpass"] = pg.overpass_id(hot["acq_datetime"], hot["satellite"], cfg["overpass_gap_min"])
steps = pg.progression(fire.geometry, hot, cfg["overpass_gap_min"])
passes = []
for s in steps.itertuples():
    g = hot[hot["overpass"] == s.overpass]
    passes.append({"t": s.time_utc.isoformat(), "sat": s.satellite, "n": s.n_detections, "frp": round(s.frp_mw),
                   "seen": round(s.seen_ha), "pixels": [
                       [*px(x - a * 500, y + b * 500), round(a * 1000 / grid.cell, 2), round(b * 1000 / grid.cell, 2)]
                       for x, y, a, b in zip(g["x"], g["y"], g["scan"], g["track"], strict=True)]})
box = gpd.GeoSeries.from_wkt([f"POLYGON(({x0} {y0},{x0 + 26000} {y0},{x0 + 26000} {y0 - 18000},{x0} {y0 - 18000},"
                              f"{x0} {y0}))"], crs=grid.crs)[0]
govs = load_governorates(data / "raw" / "governorates.geojson").to_crs(grid.crs)
borders = [[px(*p[:2]) for p in line.coords] for b in govs.geometry.boundary
           for line in getattr(b.intersection(box), "geoms", [b.intersection(box)]) if line.geom_type == "LineString" and not line.is_empty]
land = rings(govs.geometry.buffer(60).union_all().intersection(box))
inside = rasterize([fire.geometry], grid.shape, transform=grid.transform).astype(bool) & mask
counts = np.bincount(classify(risk[0], breaks)[inside].astype(int), minlength=6)[1:]
lon, lat = grid.to_lonlat(np.array([cx]), np.array([cy]))
out = {"id": str(sys.argv[1]), "governorate": fire.governorate, "area_ha": int(fire.area_ha),
       "fire_date": f"{fire.fire_date:%Y-%m-%d}", "final_date": f"{fire.final_date:%Y-%m-%d}",
       "lon": round(float(lon[0]), 3), "lat": round(float(lat[0]), 3), "role": fire.role,
       "cells": [2 * HALF_W, 2 * HALF_H], "cell_m": grid.cell, "perimeter": rings(fire.geometry), "borders": borders,
       "land": land,
       "risk": ["".join(map(str, row)) for row in cls], "risk_in_perimeter": counts.tolist(),
       "passes": passes, "shade": base64.b64encode(buf.getvalue()).decode()}
(ASSETS / "ui" / "replay-data.js").write_text("window.REPLAY = " + json.dumps(out) + ";\n", encoding="utf-8")
print({k: v for k, v in out.items() if k not in ("perimeter", "borders", "land", "risk", "passes", "shade")}, len(passes))
