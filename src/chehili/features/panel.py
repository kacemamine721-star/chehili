"""Predictor values of every forest cell, month by month, cached in memory.

The same values as `features.extract.extract` (static layers + the stack of the month BEFORE the sample
month), but read once per month and kept for the forest cells only, so that hundreds of resampled sample
tables (Monte Carlo sensitivity) and the population test set cost no extra disk reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tn_wildfire.features.extract import cube_path
from tn_wildfire.features.sampling import predictor_month
from tn_wildfire.geo.grid import Grid, read_raster


class ForestPanel:
    def __init__(
        self,
        grid: Grid,
        mask: np.ndarray,
        static: np.ndarray,
        static_names: list[str],
        cube_dir: Path,
        extra: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.grid, self.cube_dir = grid, cube_dir
        rows, cols = np.nonzero(mask)
        self.cell_id = grid.cell_id(rows, cols)
        self._pos = pd.Series(np.arange(len(self.cell_id)), index=self.cell_id)
        cols_static = {n: static[i, rows, cols] for i, n in enumerate(static_names) if n != "aoi"}
        cols_static |= {n: a[rows, cols] for n, a in (extra or {}).items()}
        self.static = pd.DataFrame(cols_static)
        self._rows, self._cols = rows, cols
        self._monthly: dict[tuple[int, int], np.ndarray] = {}
        self.monthly_names: list[str] | None = None

    def __len__(self) -> int:
        return len(self.cell_id)

    def positions(self, cell_id: np.ndarray) -> np.ndarray:
        """Row positions of cells in the panel; raises for a cell outside the forest mask."""
        pos = self._pos.reindex(cell_id).to_numpy()
        if np.isnan(pos.astype(float)).any():
            raise KeyError("sample cells outside the forest mask")
        return pos.astype(int)

    def monthly(self, year: int, month: int) -> np.ndarray:
        """(n_forest_cells, n_bands) predictors of calendar month (year, month); raises if the file is missing."""
        key = (int(year), int(month))
        if key not in self._monthly:
            path = cube_path(self.cube_dir, *key)
            if not path.exists():
                raise FileNotFoundError(f"monthly predictors missing: {path} (run `tn-wildfire cube`)")
            arr, names = read_raster(path, self.grid)
            if self.monthly_names is None:
                self.monthly_names = list(names)
            elif list(names) != self.monthly_names:
                raise ValueError(f"band names of {path} differ from the other months")
            self._monthly[key] = arr[:, self._rows, self._cols].T.astype("float32")
        return self._monthly[key]

    def frame(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Samples (cell_id, year, month, ...) + static + previous-month predictors (as `extract`)."""
        df = samples.reset_index(drop=True).copy()
        pos = self.positions(df["cell_id"].to_numpy())
        df = pd.concat([df, self.static.iloc[pos].reset_index(drop=True)], axis=1)
        df["pred_year"], df["pred_month"] = predictor_month(df["year"], df["month"])
        parts, index = [], []
        for (py, pm), g in df.groupby(["pred_year", "pred_month"]):
            parts.append(self.monthly(py, pm)[pos[g.index.to_numpy()]])
            index.append(g.index.to_numpy())
        vals = np.empty((len(df), len(self.monthly_names)), dtype="float32")
        for a, ix in zip(parts, index, strict=True):
            vals[ix] = a
        return pd.concat([df, pd.DataFrame(vals, columns=self.monthly_names)], axis=1)

    def population(
        self,
        fires: pd.DataFrame,
        years: list[int],
        season: list[int],
        nonfire_fraction: float,
        seed: int,
    ) -> pd.DataFrame:
        """Every forest cell-month of `years` x `season`: label 1 if it is a fire sample, else 0.

        Non-fire cell-months are subsampled uniformly (fraction `nonfire_fraction`, seeded) and get
        weight 1 / fraction, fires weight 1, so weighted metrics estimate the full population.
        """
        if not 0 < nonfire_fraction <= 1:
            raise ValueError("nonfire_fraction must be in (0, 1]")
        rng = np.random.default_rng(seed)
        fire_keys = set(zip(fires["cell_id"], fires["year"], fires["month"], strict=True))
        out = []
        for y in years:
            for m in season:
                lab = np.fromiter(
                    ((c, y, m) in fire_keys for c in self.cell_id.tolist()), dtype=bool, count=len(self)
                )
                keep = lab | (rng.random(len(self)) < nonfire_fraction)
                out.append(
                    pd.DataFrame(
                        {
                            "cell_id": self.cell_id[keep],
                            "year": y,
                            "month": m,
                            "label": lab[keep].astype(int),
                            "weight": np.where(lab[keep], 1.0, 1.0 / nonfire_fraction),
                        }
                    )
                )
        return self.frame(pd.concat(out, ignore_index=True))
