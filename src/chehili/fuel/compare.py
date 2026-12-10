"""GLC_FCS30D (Zhang et al. 2024, ESSD 16:1353) as a stand-in for our vegetation map: its classes in our groups (D-059).

The groups and every code are fixed in DECISIONS D-059, step 1, before any result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FORESTS = {"broadleaf": [51, 52, 61, 62], "conifer": [71, 72, 81, 82], "mixed": [91, 92]}
SCRUB = [120, 121, 122]
OPEN_LAND = [130, 140, 150, 152, 153, 200, 201, 202]  # sparse shrubland (152) has under 15 % cover
ORCHARD, FIELD = [12], [10, 11, 20]


def _table(groups: dict[str, list[int]]) -> np.ndarray:
    t = np.full(256, "other", dtype=object)
    for g, codes in groups.items():
        t[codes] = g
    return t


# GLC_FCS30D code -> group of the blind check (fuel/check.py GROUP); anything else is "other"
CHECK = _table({"wooded": sum(FORESTS.values(), []), "scrub": SCRUB, "open_land": OPEN_LAND,
                "orchard": ORCHARD, "field": FIELD})
# GLC_FCS30D code -> broad group (fuel/labels.py BROAD); mixed forest stays "mixed"
BROAD = _table({**FORESTS, "scrub": SCRUB, "steppe": OPEN_LAND, "farm": ORCHARD + FIELD})


def groups(codes, table: np.ndarray) -> pd.Series:
    """Group of each GLC_FCS30D code (0 or an unknown code: "other")."""
    c = np.asarray(codes, dtype=int)
    if ((c < 0) | (c > 255)).any():
        raise ValueError("GLC_FCS30D codes are 0-255")
    return pd.Series(table[c], index=codes.index if isinstance(codes, pd.Series) else None)


def agreement(truth: pd.Series, mapped: pd.Series) -> dict:
    """Agreement and macro F1 over the groups of `truth` (a group only `mapped` has is a miss, not a class)."""
    from sklearn import metrics as mt

    labels = sorted(truth.unique())
    return {"places": len(truth), "agreement": float(mt.accuracy_score(truth, mapped)),
            "macro_f1": float(mt.f1_score(truth, mapped, labels=labels, average="macro", zero_division=0))}


def per_group(truth: pd.Series, mapped: pd.Series) -> pd.DataFrame:
    """Precision, recall and F1 of every group of `truth`, with the number of places in it and mapped as it."""
    from sklearn import metrics as mt

    labels = sorted(truth.unique())
    a = mt.precision_recall_fscore_support(truth, mapped, labels=labels, zero_division=0)
    return pd.DataFrame({"group": labels, "precision": a[0], "recall": a[1], "f1": a[2], "places": a[3],
                         "mapped": [int((mapped == g).sum()) for g in labels]})


# broad types of GLC_FCS30D whose change between two years sends a pixel to the model of that year (D-059 step 3)
TYPE = np.zeros(256, int)  # 0: no value
for _k, _codes in enumerate([sum(FORESTS.values(), []), SCRUB, [130, 140, 150, 152, 153], ORCHARD + FIELD, [190],
                             [200, 201, 202], [*range(180, 188), 210]], 1):
    TYPE[_codes] = _k


def guard(before: np.ndarray, after: np.ndarray, burned: np.ndarray) -> np.ndarray:
    """Pixels whose class must come from the year before: GLC_FCS30D type changed between `before` and `after`, or
    `burned` (an EFFIS outline from that year on). Elsewhere the later map holds."""
    return (TYPE[before] != TYPE[after]) | burned


def verdict(rows: pd.DataFrame, stable_min: float, inside_ratio: float, fires_share: float) -> pd.DataFrame:
    """Per variant: calibration fires checked, share passing (a), (b) and both, and whether the variant passes (D-059).

    `rows`: `fuel_years.csv`; only fires with `inside_px` (calibration fires with a 2024 map after them) are checked.
    """
    d = rows[rows["inside_px"].notna()].copy()
    d["pass_a"] = d["stable_same_group"] >= stable_min
    d["pass_b"] = d["inside_changed_group"] >= inside_ratio * d["outside_changed_group"]
    d["pass_both"] = d["pass_a"] & d["pass_b"]
    out = d.groupby("variant", sort=False).agg(fires=("effis_id", "size"), pass_a=("pass_a", "mean"),
                                               pass_b=("pass_b", "mean"), pass_both=("pass_both", "mean"),
                                               median_stable_same_group=("stable_same_group", "median"))
    out["passes"] = out["pass_both"] >= fires_share
    out["passes_b"] = out["pass_b"] >= fires_share
    return out.reset_index()
