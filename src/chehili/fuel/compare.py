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
