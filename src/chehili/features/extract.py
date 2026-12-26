"""Attach predictor values to samples: static layers + the monthly stack of the month BEFORE each sample."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from chehili.features.sampling import predictor_month
from chehili.geo.grid import Grid, read_raster

log = logging.getLogger(__name__)

# static bands that are not predictors (masks / identifiers / categorical)
NON_PREDICTOR_STATIC = {"aoi", "gov_id", "lc_major", "forest_frac"}
# population 2020, roads 2026: later than most fires, never a predictor (rule 3, D-096)
LATE_MAPS = {"pop_log", "dist_road_m", "spi3"}  # spi3: its normal, 1991-2020, holds later years (D-106)


def cube_path(cube_dir: Path, year: int, month: int) -> Path:
    return cube_dir / f"cube_{year}_{month:02d}.tif"


def extract(
    samples: pd.DataFrame,
    grid: Grid,
    static: np.ndarray,
    static_names: list[str],
    cube_dir: Path,
    extra_static: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Return samples with static + monthly predictor columns, plus gov_id, pred_year, pred_month.

    A missing monthly stack raises FileNotFoundError: values are never invented.
    """
    df = samples.copy()
    r, c = grid.rowcol_from_id(df["cell_id"].to_numpy())
    for i, name in enumerate(static_names):
        if name in ("aoi",):
            continue
        df[name] = static[i, r, c]
    for name, arr in (extra_static or {}).items():
        df[name] = arr[r, c]
    df["pred_year"], df["pred_month"] = predictor_month(df["year"], df["month"])
    parts = []
    for (py, pm), g in df.groupby(["pred_year", "pred_month"]):
        path = cube_path(cube_dir, int(py), int(pm))
        if not path.exists():
            raise FileNotFoundError(f"monthly predictors missing: {path} (run `chehili cube`)")
        arr, names = read_raster(path, grid)
        gr, gc = grid.rowcol_from_id(g["cell_id"].to_numpy())
        vals = pd.DataFrame(arr[:, gr, gc].T, columns=names, index=g.index)
        parts.append(vals)
    monthly = pd.concat(parts).loc[df.index]
    return pd.concat([df, monthly], axis=1)


def predictor_columns(static_names: list[str], monthly_names: list[str], extra: list[str]) -> list[str]:
    names = [n for n in static_names if n not in NON_PREDICTOR_STATIC] + list(extra) + list(monthly_names)
    return [n for n in names if n not in LATE_MAPS]
