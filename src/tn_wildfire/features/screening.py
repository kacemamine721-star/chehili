"""Correlation screening on TRAINING samples only: drop variables until no pair has |r| > max_abs_r."""

from __future__ import annotations

import numpy as np
import pandas as pd


def screen(train: pd.DataFrame, columns: list[str], max_abs_r: float = 0.8) -> tuple[list[str], list[dict]]:
    """Greedy: while some |r| > max_abs_r, drop the variable of the worst pair with the higher mean |r|
    to all other kept variables. Returns (kept columns in original order, log of drops)."""
    kept = list(columns)
    dropped: list[dict] = []
    while True:
        corr = train[kept].corr(method="pearson").abs()
        np.fill_diagonal(corr.values, 0.0)
        i, j = np.unravel_index(np.nanargmax(corr.values), corr.shape)
        r = corr.values[i, j]
        if not np.isfinite(r) or r <= max_abs_r:
            break
        a, b = kept[i], kept[j]
        victim = a if corr[a].mean() >= corr[b].mean() else b
        dropped.append({"dropped": victim, "pair": [a, b], "abs_r": round(float(r), 3)})
        kept.remove(victim)
    return kept, dropped
