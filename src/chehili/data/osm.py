"""Distance predictors computed locally on the grid: roads (OpenStreetMap), cropland and built-up (land-cover fractions
of the static layers, i.e. GLC_FCS30D 2011 when the region sets `forest.landcover_year`, D-025)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import requests
from scipy.ndimage import distance_transform_edt

from chehili.geo.grid import Grid

log = logging.getLogger(__name__)

# OSM highway classes counted as roads (tracks and paths are excluded: they are not mapped consistently)
ROAD_CLASSES = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
    "service",
    "living_street",
}


def download_geofabrik(url: str, out: Path) -> Path:
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
        with tmp.open("rb") as fh:
            magic = fh.read(2)
        if magic != b"PK":
            tmp.unlink()
            raise ValueError(f"{url} did not return a zip archive (moved? check the Geofabrik page)")
        tmp.rename(out)
    log.info("downloaded %s", out)
    return out


def road_distance(zip_path: Path, layer: str, grid: Grid, fine_cell: float = 50.0) -> np.ndarray:
    """Mean distance (m) from each 250 m cell to the nearest OSM road, computed on a `fine_cell` grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    xmin, ymin, xmax, ymax = grid.bounds
    lon0, lat0, lon1, lat1 = grid.lonlat_bbox(0.05)
    roads = gpd.read_file(f"zip://{zip_path}!{layer}.shp", bbox=(lon0, lat0, lon1, lat1))
    roads = roads[roads["fclass"].isin(ROAD_CLASSES)].to_crs(grid.crs)
    factor = int(round(grid.cell / fine_cell))
    h, w = grid.height * factor, grid.width * factor
    tr = from_origin(grid.x0, grid.y0, fine_cell, fine_cell)
    mask = rasterize(
        ((g, 1) for g in roads.geometry),
        out_shape=(h, w),
        transform=tr,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    dist = distance_transform_edt(mask == 0) * fine_cell
    coarse = dist.reshape(grid.height, factor, grid.width, factor).mean(axis=(1, 3))
    log.info("roads: %d features, distance range %.0f-%.0f m", len(roads), coarse.min(), coarse.max())
    return coarse.astype("float32")


def class_distance(fraction: np.ndarray, cell: float, threshold: float = 0.5) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest cell whose class fraction >= threshold (250 m)."""
    target = np.nan_to_num(fraction, nan=0.0) >= threshold
    if not target.any():
        raise ValueError("no target cells: distance undefined")
    return (distance_transform_edt(~target) * cell).astype("float32")
