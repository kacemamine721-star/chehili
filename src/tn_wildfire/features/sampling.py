"""Fire and non-fire samples on the 250 m grid (Projects.pdf, Project 6, "Fire data and sampling").

Fire samples: season events whose first detection falls in a forest cell; one sample per cell per month.
Non-fire samples: random forest cells at least `buffer_m` from every vegetation hotspot of the whole period,
random season month, one per cell per month, `ratio` times the number of fires of the same year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from tn_wildfire.geo.grid import Grid


def forest_cells(static: np.ndarray, names: list[str], min_fraction: float) -> np.ndarray:
    """Boolean (rows, cols) mask: inside the study area and forest_frac >= min_fraction."""
    aoi = static[names.index("aoi")] > 0.5
    forest = static[names.index("forest_frac")] >= min_fraction
    return aoi & forest


def fire_samples(
    events: pd.DataFrame, forest_mask: np.ndarray, grid: Grid, season: list[int]
) -> pd.DataFrame:
    """One row per (cell, year, month) with at least one event starting there in a forest cell."""
    ev = events[events["month"].isin(season) & (events["cell_id"] >= 0)].copy()
    r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
    ev = ev[forest_mask[r, c]]
    ev = ev.sort_values("start").drop_duplicates(["cell_id", "year", "month"], keep="first")
    out = ev[["cell_id", "year", "month", "event", "start", "n_hotspots"]].copy()
    out["label"] = 1
    return out.reset_index(drop=True)


def nonfire_samples(
    fires: pd.DataFrame,
    forest_mask: np.ndarray,
    hotspot_xy: np.ndarray,
    grid: Grid,
    season: list[int],
    ratio: float,
    buffer_m: float,
    seed: int,
) -> pd.DataFrame:
    """Random non-fire (cell, year, month) samples, `ratio` x fires per year, >= buffer_m from all hotspots.

    Deterministic for a given seed. Raises if there are not enough candidate cells.
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.nonzero(forest_mask)
    cand = grid.cell_id(rows, cols)
    if buffer_m > 0 and len(hotspot_xy):
        cx, cy = grid.center_xy(rows, cols)
        d, _ = cKDTree(hotspot_xy).query(np.c_[cx, cy], k=1)
        cand = cand[d >= buffer_m]
    out = []
    for year, n_fire in fires.groupby("year").size().items():
        n = int(round(ratio * n_fire))
        # sample (cell, month) pairs without replacement
        if n > len(cand) * len(season):
            raise ValueError(f"not enough candidate cells for {n} non-fire samples in {year}")
        picked: set[tuple[int, int]] = set()
        while len(picked) < n:
            k = n - len(picked)
            cells = rng.choice(cand, size=k, replace=True)
            months = rng.choice(season, size=k, replace=True)
            picked.update(zip(cells.tolist(), months.tolist(), strict=True))
        sel = sorted(picked)[:n] if len(picked) > n else sorted(picked)
        out.append(pd.DataFrame({"cell_id": [s[0] for s in sel], "year": year, "month": [s[1] for s in sel]}))
    neg = pd.concat(out, ignore_index=True)
    neg["label"] = 0
    return neg


def predictor_month(year: pd.Series, month: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Year/month whose predictors are used for a sample in (year, month): the previous calendar month."""
    py = year.where(month > 1, year - 1)
    pm = (month - 2) % 12 + 1
    return py, pm
