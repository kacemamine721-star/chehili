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
    month_p: np.ndarray | None = None,
) -> pd.DataFrame:
    """Random non-fire (cell, year, month) samples, `ratio` x fires per year, >= buffer_m from the hotspots
    given in `hotspot_xy` (metres, grid CRS).

    `month_p`: probabilities over `season` for the sample month (None = uniform, as in the baseline).
    A (cell, year, month) that is a fire sample is never drawn as non-fire (possible when buffer_m = 0).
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
        taken = set(
            zip(
                fires.loc[fires["year"] == year, "cell_id"].tolist(),
                fires.loc[fires["year"] == year, "month"].tolist(),
                strict=True,
            )
        )
        picked: set[tuple[int, int]] = set()
        while len(picked) < n:
            k = n - len(picked)
            cells = rng.choice(cand, size=k, replace=True)
            months = rng.choice(season, size=k, replace=True, p=month_p)
            picked.update(p for p in zip(cells.tolist(), months.tolist(), strict=True) if p not in taken)
        sel = sorted(picked)[:n] if len(picked) > n else sorted(picked)
        out.append(pd.DataFrame({"cell_id": [s[0] for s in sel], "year": year, "month": [s[1] for s in sel]}))
    neg = pd.concat(out, ignore_index=True)
    neg["label"] = 0
    return neg


def fire_month_p(fires: pd.DataFrame, season: list[int]) -> np.ndarray:
    """Share of fire samples per season month (for month-matched non-fire samples)."""
    counts = fires["month"].value_counts().reindex(season, fill_value=0).to_numpy(float)
    if counts.sum() == 0:
        raise ValueError("no fire samples to match months on")
    return counts / counts.sum()


def nonfire_by_split(
    fires: pd.DataFrame,
    forest_mask: np.ndarray,
    hotspots: pd.DataFrame,
    grid: Grid,
    season: list[int],
    ratio: float,
    buffer_m: float,
    seed: int,
    splits: list[list[int]],
    scope: str = "split",
    month_matching: bool = False,
) -> pd.DataFrame:
    """Non-fire samples for every split (e.g. train / test / external years).

    scope "split": the buffer uses the hotspots of the split's own years only, so training samples carry no
    information about where test-year fires burned. scope "all": hotspots of every year (baseline).
    `hotspots` needs columns x, y (m, grid CRS) and year. Each split gets its own seed stream.
    """
    if scope not in ("split", "all"):
        raise ValueError(f"buffer scope {scope!r}")
    if scope == "all" and not month_matching:  # baseline single draw
        return nonfire_samples(
            fires, forest_mask, hotspots[["x", "y"]].to_numpy(), grid, season, ratio, buffer_m, seed
        )
    out = []
    for i, years in enumerate(splits):
        f = fires[fires["year"].isin(years)]
        if f.empty:
            continue
        h = hotspots if scope == "all" else hotspots[hotspots["year"].isin(years)]
        p = fire_month_p(f, season) if month_matching else None
        out.append(
            nonfire_samples(f, forest_mask, h[["x", "y"]].to_numpy(), grid, season, ratio, buffer_m,
                            seed + 1000 * i, month_p=p)
        )
    return pd.concat(out, ignore_index=True)


def predictor_month(year: pd.Series, month: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Year/month whose predictors are used for a sample in (year, month): the previous calendar month."""
    py = year.where(month > 1, year - 1)
    pm = (month - 2) % 12 + 1
    return py, pm
