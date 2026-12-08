"""What stands at a point today, from open files: tree cover (Meta/WRI 1 m canopy height) and ESA WorldCover 2021."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.warp import transform

from chehili.fuel.embeddings import OPTIONS

CANOPY = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{}.tif"
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
HALF = 20037508.342789244


def quadkey(x: float, y: float, zoom: int = 9) -> str:
    """Web map tile (quadkey) that holds web-mercator coordinates."""
    n = 2**zoom
    i, j = int((x + HALF) / (2 * HALF) * n), int((HALF - y) / (2 * HALF) * n)
    return "".join(str(((i >> b) & 1) + 2 * ((j >> b) & 1)) for b in range(zoom - 1, -1, -1))


def _by_file(url, keys, x, y, near: float, read, workers: int) -> np.ndarray:
    """`read(dataset, x, y)` at every point, in runs of points of the same file, sorted in squares of `near`."""
    out = np.full(len(x), np.nan)
    order = np.lexsort((x // near, y // near, keys))
    runs = [r for k in np.unique(keys) for r in np.array_split(order[keys[order] == k],
                                                               max(1, (keys == k).sum() // 60))]

    def job(r):
        with rasterio.Env(**OPTIONS), rasterio.open("/vsicurl/" + url.format(keys[r[0]])) as s:
            return r, [read(s, x[k], y[k]) for k in r]

    with ThreadPoolExecutor(workers) as ex:
        for r, v in ex.map(job, runs):
            out[r] = v
    return out


def tree_cover(x, y, crs: str, radius_m: float, height_m: float, workers: int = 24) -> np.ndarray:
    """Share (0-1) of the square of +- `radius_m` around each point where the canopy is at least `height_m` high."""
    mx, my = (np.asarray(v) for v in transform(crs, "EPSG:3857", list(x), list(y)))
    lat = np.radians(np.asarray(transform(crs, "EPSG:4326", list(x), list(y))[1]))
    half = dict(zip(zip(mx, my, strict=True), radius_m / np.cos(lat), strict=True))

    def read(s, px, py):
        r, c = s.index(px, py)
        k = int(round(half[(px, py)] / s.res[0]))
        a = s.read(1, window=((max(r - k, 0), r + k + 1), (max(c - k, 0), c + k + 1)))
        return float((a >= height_m).mean()) if a.size else np.nan

    return _by_file(CANOPY, np.array([quadkey(a, b) for a, b in zip(mx, my, strict=True)]), mx, my, 1000, read,
                    workers)


def worldcover(x, y, crs: str, workers: int = 16) -> np.ndarray:
    """ESA WorldCover 2021 code at each point."""
    lon, lat = (np.asarray(v) for v in transform(crs, "EPSG:4326", list(x), list(y)))
    keys = np.array([f"N{int(b // 3 * 3):02d}E{int(a // 3 * 3):03d}" for a, b in zip(lon, lat, strict=True)])

    def read(s, px, py):
        r, c = s.index(px, py)
        return float(s.read(1, window=((r, r + 1), (c, c + 1)))[0, 0])

    return _by_file(WORLDCOVER, keys, lon, lat, 0.01, read, workers)
