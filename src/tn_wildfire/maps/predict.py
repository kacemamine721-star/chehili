"""Susceptibility maps on the grid, risk classes, model disagreement and validation against MODIS burned area.

Values are relative susceptibility under a 1:2 fire/non-fire sampling design, not probabilities.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from tn_wildfire.features.extract import cube_path
from tn_wildfire.features.sampling import predictor_month
from tn_wildfire.geo.grid import Grid, read_raster


def feature_frame(
    grid: Grid,
    mask: np.ndarray,
    static: np.ndarray,
    static_names: list[str],
    extra: dict[str, np.ndarray],
    cube_dir: Path,
    year: int,
    month: int,
) -> pd.DataFrame:
    """Predictors of every masked cell for target (year, month), using the previous month's stack."""
    rows, cols = np.nonzero(mask)
    df = pd.DataFrame({"cell_id": grid.cell_id(rows, cols)})
    for i, n in enumerate(static_names):
        df[n] = static[i, rows, cols]
    for n, a in extra.items():
        df[n] = a[rows, cols]
    py, pm = predictor_month(pd.Series([year]), pd.Series([month]))
    arr, names = read_raster(cube_path(cube_dir, int(py[0]), int(pm[0])), grid)
    for i, n in enumerate(names):
        df[n] = arr[i, rows, cols]
    df["year"], df["month"] = year, month
    return df


def to_grid(grid: Grid, cell_id: np.ndarray, values: np.ndarray) -> np.ndarray:
    out = np.full(grid.shape, np.nan, dtype="float32")
    r, c = grid.rowcol_from_id(cell_id)
    out[r, c] = values
    return out


def class_breaks(reference: np.ndarray, n_classes: int) -> list[float]:
    """Quantile breaks of forest-cell susceptibility on the reference period (stored with the model)."""
    v = reference[np.isfinite(reference)]
    return [float(q) for q in np.quantile(v, np.linspace(0, 1, n_classes + 1)[1:-1])]


def classify(susc: np.ndarray, breaks: list[float]) -> np.ndarray:
    cls = np.digitize(susc, breaks) + 1
    return np.where(np.isfinite(susc), cls, 0).astype("uint8")


def burned_validation(susc: np.ndarray, burned: np.ndarray, classes: np.ndarray, n_classes: int) -> dict:
    """AUC of season susceptibility vs burned forest cells; burned share and area share per class."""
    ok = np.isfinite(susc) & np.isfinite(burned)
    y = burned[ok] > 0.5
    s = susc[ok]
    c = classes[ok]
    res = {"n_cells": int(ok.sum()), "n_burned": int(y.sum())}
    res["auc"] = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None
    res["per_class"] = [
        {
            "class": k,
            "share_of_forest": float(np.mean(c == k)),
            "share_of_burned": float(np.mean(c[y] == k)) if y.sum() else None,
        }
        for k in range(1, n_classes + 1)
    ]
    return res
