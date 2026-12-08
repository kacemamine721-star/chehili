"""ESA WorldCover 2021 (10 m, CC BY 4.0) from its public files. No account needed."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"


def tiles(root: Path, bounds, crs: str) -> list[Path]:
    """Files (3 x 3 degrees) that touch `bounds`; the missing ones are downloaded."""
    w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds)
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for lat in range(int(s // 3 * 3), int(np.ceil(n)), 3):
        for lon in range(int(w // 3 * 3), int(np.ceil(e)), 3):
            p = root / f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif"
            if not p.exists():
                part = p.with_suffix(".part")
                urllib.request.urlretrieve(URL + p.name, part)
                part.replace(p)
            out.append(p)
    return out


def at_points(files: list[Path], x, y, crs: str) -> np.ndarray:
    """WorldCover code under each point (0 = none)."""
    lon, lat = (np.asarray(v) for v in transform(crs, "EPSG:4326", list(x), list(y)))
    out = np.zeros(len(lon), int)
    for f in files:
        with rasterio.open(f) as s:
            b = s.bounds
            k = np.flatnonzero((lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top))
            out[k] = [v[0] for v in s.sample(np.c_[lon[k], lat[k]])]
    return out


def on_grid(files: list[Path], crs: str, aff, height: int, width: int) -> np.ndarray:
    """WorldCover code of every cell of a grid (nearest pixel)."""
    out = np.zeros((height, width), "uint8")
    for f in files:
        with rasterio.open(f) as s, WarpedVRT(s, crs=crs, transform=aff, height=height, width=width, nodata=0) as v:
            a = v.read(1)
            out = np.where(a > 0, a, out)
    return out
