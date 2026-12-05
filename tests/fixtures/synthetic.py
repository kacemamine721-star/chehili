"""SYNTHETIC TEST DATA - for tests only. Never written to data/, never used by the CLI.

A tiny grid with a forest mask and monthly stacks where the fire rule is KNOWN: fires start preferentially in
forest cells whose previous-month `vpd` is high. Tests assert that the pipeline recovers this signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tn_wildfire.data.gee import MONTHLY_BANDS, STATIC_BANDS
from tn_wildfire.geo.grid import Grid, write_raster

SEED = 42


def small_grid() -> Grid:
    return Grid(crs="EPSG:32632", cell=250.0, x0=500000.0, y0=4100000.0, width=60, height=50)


def static_stack(grid: Grid, rng: np.random.Generator) -> np.ndarray:
    h, w = grid.shape
    a = np.zeros((len(STATIC_BANDS), h, w), dtype="float32")
    a[STATIC_BANDS.index("aoi")] = 1
    a[STATIC_BANDS.index("gov_id")] = 1 + (np.arange(w)[None, :] * 5 // w)  # 5 vertical strips
    forest = np.zeros((h, w), dtype="float32")
    forest[5:45, 5:55] = 0.8  # one forest block
    a[STATIC_BANDS.index("forest_frac")] = forest
    for name in [
        "elevation",
        "slope",
        "northness",
        "eastness",
        "tpi",
        "frac_grass",
        "frac_crop",
        "frac_built",
        "pop_log",
    ]:
        a[STATIC_BANDS.index(name)] = rng.normal(size=(h, w))
    a[STATIC_BANDS.index("frac_tree")] = forest * 0.6
    a[STATIC_BANDS.index("frac_shrub")] = forest * 0.4
    a[STATIC_BANDS.index("lc_major")] = 10
    return a


def write_cube(grid: Grid, cube_dir: Path, years: list[int], months: list[int], seed: int = SEED) -> None:
    """Static file + one monthly stack per (year, month); vpd is a smooth random field, the rest noise."""
    rng = np.random.default_rng(seed)
    cube_dir.mkdir(parents=True, exist_ok=True)
    write_raster(cube_dir / "static_250m.tif", grid, static_stack(grid, rng), STATIC_BANDS, cog=False)
    h, w = grid.shape
    yy, xx = np.mgrid[0:h, 0:w]
    for y in years:
        for m in months:
            a = rng.normal(size=(len(MONTHLY_BANDS), h, w)).astype("float32")
            cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            a[MONTHLY_BANDS.index("vpd")] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 200.0) * 3
            write_raster(cube_dir / f"cube_{y}_{m:02d}.tif", grid, a, MONTHLY_BANDS, cog=False)


def planted_events(
    grid: Grid, cube_dir: Path, years: list[int], season: list[int], per_month: int, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Events whose start cell is drawn with probability proportional to exp(2 * vpd of previous month).

    Returns (events, hotspots) shaped like the outputs of `tn-wildfire events`.
    """
    from tn_wildfire.geo.grid import read_raster

    rng = np.random.default_rng(seed)
    static, names = read_raster(cube_dir / "static_250m.tif", grid)
    forest = static[names.index("forest_frac")] >= 0.5
    rows, cols = np.nonzero(forest)
    ev = []
    k = 0
    for y in years:
        for m in season:
            py, pm = (y, m - 1) if m > 1 else (y - 1, 12)
            cube, cn = read_raster(cube_dir / f"cube_{py}_{pm:02d}.tif", grid)
            w = np.exp(2.0 * cube[cn.index("vpd")][rows, cols])
            idx = rng.choice(len(rows), size=per_month, replace=False, p=w / w.sum())
            for i in idx:
                x, yv = grid.center_xy(rows[i], cols[i])
                ev.append(
                    {
                        "event": k,
                        "cell_id": int(grid.cell_id(rows[i], cols[i])),
                        "year": y,
                        "month": m,
                        "start": pd.Timestamp(y, m, 1 + k % 28, tz="UTC"),
                        "n_hotspots": 1,
                        "x": float(x),
                        "y": float(yv),
                    }
                )
                k += 1
    events = pd.DataFrame(ev)
    return events, events[["x", "y"]].copy()
