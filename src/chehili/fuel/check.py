"""Blind check of the vegetation map: random points per class, labelled on satellite pictures, then scored.

Accuracy and area with the stratified estimators of Olofsson et al. (2014, Remote Sensing of Environment 148:42-57).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# what the eye can tell apart; the inventory counts scrub with trees as wooded land
GROUP = {**dict.fromkeys(range(1, 9), "wooded"), 9: "scrub", 10: "open_land", 11: "orchard", 12: "field"}
ANSWER = {"dense_trees": "wooded", "open_trees": "wooded", "dense_bushes": "scrub", "bushes": "scrub",
          "open_land": "open_land", "orchard": "orchard", "field": "field", "other": "other"}


def draw(veg: np.ndarray, per_class: int, seed: int) -> pd.DataFrame:
    """Random pixels of each class (id, veg, row, col), shuffled in rounds so that any first part is balanced."""
    rng, out = np.random.default_rng(seed), []
    for c in sorted(GROUP):
        k = np.flatnonzero(veg.ravel() == c)
        k = rng.choice(k, min(per_class, len(k)), replace=False)
        out.append(pd.DataFrame({"veg": c, "row": k // veg.shape[1], "col": k % veg.shape[1], "turn": range(len(k))}))
    d = pd.concat(out, ignore_index=True)
    d = d.assign(r=rng.random(len(d))).sort_values(["turn", "r"]).drop(columns=["turn", "r"]).reset_index(drop=True)
    d.insert(0, "id", np.arange(1, len(d) + 1))
    return d


def score(stratum: pd.Series, truth: pd.Series, area: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Overall accuracy, and per group: user's and producer's accuracy and area with 95 % margins.

    `stratum`: map class of each point; `truth`: group seen on the picture; `area`: mapped area per class.
    """
    return score_map(stratum, stratum.map(GROUP), truth, area)


def score_map(stratum: pd.Series, mapped: pd.Series, truth: pd.Series, area: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Accuracy of any map whose group at each point is `mapped`, on points drawn by the strata `stratum`.

    Stratified estimators with strata different from the map's classes (Stehman 2014, International Journal of Remote
    Sensing 35:4923-4939); with `mapped` = group of the stratum they are those of Olofsson et al. (2014).
    `area`: area of each stratum. Margins (95 %) for the overall accuracy and the areas.
    """
    n = stratum.value_counts()
    if (n < 2).any() or not set(n.index) == set(area.index):
        raise ValueError("every mapped class needs at least two labelled points")
    w = area / area.sum()

    def mean(v: pd.Series) -> tuple[float, float]:
        """Share of the stratified land where `v` is true, and its 95 % margin."""
        m = v.groupby(stratum).mean()
        return float((w * m).sum()), float(1.96 * np.sqrt((w**2 * m * (1 - m) / (n - 1)).sum()))

    total = area.sum()
    oa, oa_m = mean(mapped == truth)
    rows = []
    for g in dict.fromkeys([*GROUP.values(), *mapped.unique(), *truth.unique()]):
        both, seen, share = mean((mapped == g) & (truth == g))[0], mean(truth == g), mean(mapped == g)[0]
        rows.append({"group": g, "mapped_ha": share * total, "area_ha": seen[0] * total,
                     "area_margin_ha": seen[1] * total, "users_accuracy": both / share if share else np.nan,
                     "producers_accuracy": both / seen[0] if seen[0] else np.nan, "points": int((mapped == g).sum())})
    return {"points": len(truth), "accuracy": oa, "margin_95": oa_m}, pd.DataFrame(rows)


def agreement(a: pd.Series, b: pd.Series) -> dict:
    """Share of the common points where two people saw the same group, and Cohen's kappa (0 = chance, 1 = always)."""
    k = a.index.intersection(b.index)
    a, b = a[k], b[k]
    same = float((a == b).mean())
    chance = float((a.value_counts(normalize=True) * b.value_counts(normalize=True)).sum())
    return {"points": len(k), "agreement": same, "kappa": (same - chance) / (1 - chance) if chance < 1 else np.nan}
