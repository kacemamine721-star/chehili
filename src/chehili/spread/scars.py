"""Burn scars at 20 m (Sentinel-2) or 30 m (Landsat 8/9) inside and around EFFIS perimeters.

dNBR = NBR before - NBR after, from cloud-masked median images, minus the median dNBR of the unburned surroundings.
A pixel is burned when it belongs to a connected patch of low-or-higher severity that contains moderate severity.
Pixels without a clear image before and after stay unknown (class 255), never unburned.
Water is left out (NBR means nothing there), and ground outside the perimeter belongs to the nearest fire of the same
weeks, so two fires never claim the same pixel unless their EFFIS perimeters overlap (D-035).
"""

from __future__ import annotations

import logging
import math

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize, shapes
from scipy import ndimage
from shapely.geometry import shape

from chehili.geo.grid import Grid

log = logging.getLogger(__name__)
UNKNOWN = 255
BANDS = ["nbr_pre", "nbr_post", "n_pre", "n_post"]


def fire_grid(geom, crs: str, cell: float, margin_m: float) -> Grid:
    """Grid around a fire, snapped to multiples of `cell` so that scars of neighbouring fires share pixels."""
    x0, y0, x1, y1 = geom.buffer(margin_m).bounds
    x0, y1 = math.floor(x0 / cell) * cell, math.ceil(y1 / cell) * cell
    return Grid(crs, float(cell), x0, y1, math.ceil((x1 - x0) / cell), math.ceil((y1 - y0) / cell))


def windows(fire, days: int) -> tuple[tuple[str, str], tuple[str, str]]:
    """(before, after) date ranges, end excluded. The fire days themselves are in neither."""
    first, last = pd.Timestamp(fire.fire_date), pd.Timestamp(fire.final_date)
    if pd.notna(fire.first_seen_utc):  # a few tier C fires have no VIIRS detection: EFFIS dates only
        seen = pd.Timestamp(fire.first_seen_utc).tz_localize(None)
        first, last = min(first, seen), max(last, seen + pd.Timedelta(hours=float(fire.observed_hours)))
    first, last = first.normalize(), last.normalize()
    f = "{:%Y-%m-%d}".format
    after = last + pd.Timedelta(days=1)
    return (f(first - pd.Timedelta(days=days)), f(first)), (f(after), f(after + pd.Timedelta(days=days)))


def image(grid: Grid, before, after, sensor: str, cfg: dict):
    """Earth Engine image with BANDS: median NBR before and after, and the number of clear images behind each."""
    import ee

    s = cfg["sensors"][sensor]
    box = ee.Geometry.Rectangle(list(grid.lonlat_bbox(0)), None, False)

    def ratio(img):
        return img.normalizedDifference([s["nir"], s["swir"]]).rename("nbr")

    def s2(a, b):
        c = cfg["cloud_score"]
        col = ee.ImageCollection(s["collection"]).filterBounds(box).filterDate(a, b)
        col = col.linkCollection(ee.ImageCollection(c["collection"]), [c["band"]])
        return col.map(lambda i: ratio(i).updateMask(i.select(c["band"]).gte(c["min"])))

    def landsat(a, b):
        col = ee.ImageCollection([])
        for k in s["collections"]:
            col = col.merge(ee.ImageCollection(k).filterBounds(box).filterDate(a, b))

        def one(i):
            # reflectance scaling first: normalizedDifference of raw counts would be wrong (offset -0.2)
            x = i.select([s["nir"], s["swir"]]).multiply(0.0000275).add(-0.2).max(0.0001)
            return ratio(x).updateMask(i.select("QA_PIXEL").bitwiseAnd(0b11111).eq(0))  # fill, cloud, cirrus, shadow
        return col.map(one)

    pre, post = ({"s2": s2, "landsat": landsat}[sensor](*w) for w in (before, after))
    out = ee.Image.cat([pre.median(), post.median(), pre.count().unmask(0), post.count().unmask(0)])
    return out.rename(BANDS).toFloat()


def water_image(cfg: dict):
    """Earth Engine image `water`: 1 on sea, lakes and rivers, 0 on land."""
    import ee

    w = cfg["water"]
    return ee.ImageCollection(w["collection"]).select(w["band"]).mosaic().gt(0).rename("water").toFloat()


def nearest(own, others: list, grid: Grid) -> np.ndarray:
    """True where `own` is at least as close as every other perimeter."""
    def distance(geoms):
        hit = rasterize(geoms, grid.shape, transform=grid.transform, all_touched=True).astype(bool)
        return ndimage.distance_transform_edt(~hit) if hit.any() else np.full(grid.shape, np.inf)

    return distance([own]) <= distance(others) if others else np.ones(grid.shape, bool)


def classify(
    dnbr: np.ndarray, touch: np.ndarray, reach: np.ndarray, ring: np.ndarray, cell: float, cfg: dict
) -> tuple[np.ndarray, float]:
    """(severity 0-4, UNKNOWN where dNBR is missing; offset that was subtracted). A patch counts when it
    enters `touch`; it is followed inside `reach`, outside which the class is 0."""
    ref = dnbr[ring & np.isfinite(dnbr)]
    if len(ref) < 100:
        raise ValueError("no clear unburned surroundings")
    off = float(np.median(ref))
    d = dnbr - off
    low = (np.nan_to_num(d, nan=-9) >= cfg["edge_dnbr"]) & reach
    lab, n = ndimage.label(low)  # joined by pixel sides only, so scattered noise does not chain up
    core = np.unique(lab[low & (d >= cfg["core_dnbr"])])
    core = core[np.isin(core, np.unique(lab[touch & low]))]
    area = np.bincount(lab.ravel(), minlength=n + 1) * cell**2 / 1e4
    keep = np.zeros(n + 1, bool)
    keep[core] = area[core] >= cfg["min_patch_ha"]
    sev = np.where(keep[lab], np.digitize(np.nan_to_num(d), cfg["severity_edges"]), 0).astype("uint8")
    sev[reach & ~np.isfinite(d)] = UNKNOWN
    return sev, off


def measure(
    fire, stack: np.ndarray, water: np.ndarray, others: list, grid: Grid, cfg: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(dNBR after offset, severity, summary) of one fire; areas in ha, agreement with the EFFIS perimeter.
    `water`: bool, same grid; `others`: perimeters of the other fires of the same weeks."""
    dnbr = stack[0] - stack[1]

    def inside(g):
        return rasterize([g], grid.shape, transform=grid.transform).astype(bool)

    radius = math.sqrt(fire.area_ha * 1e4 / math.pi)
    reach_m = max(cfg["touch_m"], min(cfg["reach_m"], cfg["reach_radii"] * radius))
    mine = nearest(fire.geometry, others, grid) & ~water
    effis = inside(fire.geometry) & ~water
    touch, reach = inside(fire.geometry.buffer(cfg["touch_m"])) & mine, inside(fire.geometry.buffer(reach_m)) & mine
    land = ~water & ~inside(fire.geometry)
    if others:
        land &= ~rasterize(others, grid.shape, transform=grid.transform).astype(bool)
    ring = land & inside(fire.geometry.buffer(cfg["ring_m"][1])) & ~inside(fire.geometry.buffer(cfg["ring_m"][0]))
    near_ring = (ring & np.isfinite(dnbr)).sum() < 100  # small island: use the land right around the perimeter
    ring = land if near_ring else ring
    sev, off = classify(dnbr, touch, reach, ring, grid.cell, cfg)
    burned, known, ha = (sev > 0) & (sev != UNKNOWN), sev != UNKNOWN, grid.cell**2 / 1e4
    union = ((burned | effis) & known).sum()
    out = {
        "effis_id": fire.effis_id, "fire_date": f"{fire.fire_date:%Y-%m-%d}", "governorate": fire.governorate,
        "tier": fire.tier, "effis_ha": float(fire.area_ha), "scar_ha": float(burned.sum() * ha),
        "outside_effis_ha": float((burned & ~effis).sum() * ha),
        "unknown_share": float((effis & ~known).sum() / effis.sum()),
        "iou_effis": float((burned & effis).sum() / union) if union else np.nan,
        "unburned_inside_effis": float((effis & known & ~burned).sum() / max((effis & known).sum(), 1)),
        "near_ring": bool(near_ring), "offset": off,
        "n_pre": float(np.median(stack[2][effis])), "n_post": float(np.median(stack[3][effis])),
        **{f"sev{k}_ha": float((sev == k).sum() * ha) for k in range(1, 5)},
    }
    return (dnbr - off).astype("float32"), sev, out


def flags(t: pd.DataFrame, cfg: dict) -> pd.Series:
    """Warnings per scar, separated by '; ' (empty = none). `iou_sensors` is NaN when only one sensor saw the fire."""
    c = cfg["check"]
    tests = {
        "few images": t[["n_pre", "n_post"]].min(axis=1) < c["min_images"],
        "clouds": t["unknown_share"] > c["max_unknown"],
        "surroundings changed": (t["offset"].abs() > c["max_offset"]) | t["near_ring"].astype(bool),
        "differs from EFFIS": ~(t["iou_effis"] >= c["min_iou_effis"])
        | (t["outside_effis_ha"] > c["max_outside"] * t["effis_ha"]),
        "sensors disagree": t["iou_sensors"] < c["min_iou_sensors"],
    }
    return pd.Series(["; ".join(k for k, v in tests.items() if v.loc[i]) for i in t.index], index=t.index, dtype=object)


def sensor_iou(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame) -> pd.Series:
    """Intersection over union of the scars of the same fire in two sensors, by effis_id (common fires only)."""
    g, h = (x.set_index("effis_id").geometry.buffer(0) for x in (a, b))
    i = g.index.intersection(h.index)
    g, h = g.loc[i], h.loc[i]
    return g.intersection(h, align=False).area / g.union(h, align=False).area


def polygon(sev: np.ndarray, grid: Grid, effis_id: str) -> gpd.GeoDataFrame:
    """The scar as one multi-part polygon."""
    b = ((sev > 0) & (sev != UNKNOWN)).astype("uint8")
    geo = [shape(g) for g, _ in shapes(b, mask=b.astype(bool), transform=grid.transform)]
    parts = gpd.GeoDataFrame({"effis_id": [effis_id] * len(geo)}, geometry=geo, crs=grid.crs)
    return parts.dissolve("effis_id").reset_index()
