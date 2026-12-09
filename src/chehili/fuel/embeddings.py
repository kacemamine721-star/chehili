"""AlphaEarth satellite embeddings at 20 m from the public files on Source Cooperative (CC BY 4.0). No account needed.

"The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
The files hold 64 bands of 8-bit values; their first overview is the normalised mean at 20 m.
Blocks of 1024 x 1024 pixels (20.48 km) are stored north-up in one folder per year.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

log = logging.getLogger(__name__)
URL = "https://data.source.coop/tge-labs/aef/v1/annual/"
BUCKET = "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/"
CELL, BLOCK, PER_FILE = 20, 1024, 4
SIDE = CELL * BLOCK  # metres
ORIGIN = 500000 % SIDE  # block edges: x = ORIGIN + i * SIDE; y = j * SIDE
NODATA = -128
OPTIONS = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "6", "GDAL_HTTP_RETRY_DELAY": "3",
           "GDAL_HTTP_TIMEOUT": "120", "GDAL_CACHEMAX": 512}


def decode(a: np.ndarray) -> np.ndarray:
    """Stored 8-bit values -> embedding values between -1 and 1; missing pixels become NaN."""
    v = a.astype("float32") / 127.5
    return np.where(a == NODATA, np.nan, v * np.abs(v))


def block_of(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Block number (i, j) of map coordinates in metres; j counts from the equator to the north."""
    return np.floor((np.asarray(x) - ORIGIN) / SIDE).astype(int), np.floor(np.asarray(y) / SIDE).astype(int)


def path_of(root: Path, i: int, j: int) -> Path:
    return root / f"e{i:03d}_n{j:03d}.tif"


def _read(url: str, window, tries: int = 8) -> np.ndarray:
    """All bands of a window of the 20 m overview, north-up. A slow or broken connection is tried again."""
    for k in range(tries):
        try:
            with rasterio.Env(**OPTIONS), rasterio.open("/vsicurl/" + url, OVERVIEW_LEVEL=0) as s:
                if s.transform.e < 0 or s.res != (CELL, CELL):
                    raise ValueError(f"unexpected layout: {url}")
                return s.read(window=window)[:, ::-1]  # the files start in the south
        except rasterio.errors.RasterioIOError:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def download(root: Path, index: pd.DataFrame, crs: str, blocks: list[tuple[int, int]], workers: int = 10) -> None:
    """Fetch the missing `blocks` of one year. `index`: rows of the public index for that year."""
    files = index[index["crs"] == crs]
    root.mkdir(parents=True, exist_ok=True)

    def job(b):
        i, j = b
        out = path_of(root, i, j)
        x, y = ORIGIN + i * SIDE, j * SIDE
        f = files[(files["utm_west"] <= x) & (files["utm_east"] > x)
                  & (files["utm_south"] <= y) & (files["utm_north"] > y)]
        if len(f) != 1:
            raise ValueError(f"block {b}: {len(f)} files")
        f = f.iloc[0]
        c, r = int((x - f["utm_west"]) / CELL), int((y - f["utm_south"]) / CELL)
        a = _read(f["path"].replace(BUCKET, URL), ((r, r + BLOCK), (c, c + BLOCK)))
        part = out.with_suffix(".part")
        with rasterio.open(part, "w", driver="GTiff", width=BLOCK, height=BLOCK, count=64, dtype="int8", crs=crs,
                           transform=from_origin(x, y + SIDE, CELL, CELL), nodata=NODATA, compress="zstd",
                           tiled=True, blockxsize=256, blockysize=256, interleave="pixel") as d:
            d.write(a)
        part.replace(out)

    todo = [b for b in blocks if not path_of(root, *b).exists()]
    log.info("embeddings: %d blocks, %d to fetch", len(blocks), len(todo))
    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(job, todo), 1):
            if n % 10 == 0 or n == len(todo):
                log.info("embeddings: %d / %d", n, len(todo))


def at_points(root: Path, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Embedding (points x 64) of the 20 m pixel under each point; NaN where the block was not downloaded."""
    i, j = block_of(x, y)
    out = np.full((len(i), 64), np.nan, "float32")
    for b in sorted(set(zip(i.tolist(), j.tolist(), strict=True))):
        k = np.flatnonzero((i == b[0]) & (j == b[1]))
        if not path_of(root, *b).exists():
            log.warning("embeddings: no block %s for %d points", b, len(k))
            continue
        with rasterio.open(path_of(root, *b)) as s:
            a = s.read()
            c = ((x[k] - s.transform.c) // CELL).astype(int)
            r = ((s.transform.f - y[k]) // CELL).astype(int).clip(0, BLOCK - 1)
        out[k] = decode(a[:, r, c]).T
    return out


def window(root: Path, west: float, north: float, width: int, height: int) -> np.ndarray:
    """Stored values (64 x height x width, int8, north-up) of the 20 m pixels of a window whose north-west corner is
    (west, north), in metres on the block grid (multiples of CELL from ORIGIN); NODATA where no block was downloaded."""
    if (west - ORIGIN) % CELL or north % CELL:
        raise ValueError("the window is not on the 20 m grid of the blocks")
    out = np.full((64, height, width), NODATA, "int8")
    east, south = west + width * CELL, north - height * CELL
    i0, j0 = block_of(west, south)
    i1, j1 = block_of(east - CELL, north - CELL)
    for i in range(int(i0), int(i1) + 1):
        for j in range(int(j0), int(j1) + 1):
            p = path_of(root, i, j)
            if not p.exists():
                log.warning("embeddings: no block %s", (i, j))
                continue
            bx, btop = ORIGIN + i * SIDE, (j + 1) * SIDE
            c0, c1 = max(west, bx), min(east, bx + SIDE)
            r0, r1 = min(north, btop), max(south, btop - SIDE)  # north and south edges of the overlap
            with rasterio.open(p) as s:
                a = s.read(window=((int((btop - r0) // CELL), int((btop - r1) // CELL)),
                                   (int((c0 - bx) // CELL), int((c1 - bx) // CELL))))
            out[:, int((north - r0) // CELL):int((north - r1) // CELL),
                int((c0 - west) // CELL):int((c1 - west) // CELL)] = a
    return out
