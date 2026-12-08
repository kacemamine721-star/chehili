"""Burn scars: windows never touch the fire days, patches need a core, clouds stay unknown (synthetic only)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from shapely.geometry import box

from chehili.settings import load_config
from chehili.spread import scars as sc

CFG = load_config("scars")


def test_windows_exclude_the_fire():
    f = SimpleNamespace(fire_date=pd.Timestamp("2023-07-24"), final_date=pd.Timestamp("2023-07-24"),
                        first_seen_utc=pd.Timestamp("2023-07-24 12:00", tz="UTC"), observed_hours=37.0)
    assert sc.windows(f, 60) == (("2023-05-25", "2023-07-24"), ("2023-07-27", "2023-09-25"))  # last seen 26 July 01:00


def test_classification_removes_offset_needs_a_core_and_keeps_clouds_unknown():
    d = np.full((60, 60), 0.05)  # seasonal drying everywhere
    d[10:20, 10:20] = 0.50  # burned patch (4 ha at 20 m)
    d[20:22, 10:20] = 0.20  # its low-severity edge
    d[10:20, 40:50] = 0.20  # low severity alone: not a burn
    d[12, 12] = np.nan  # cloud
    search = np.zeros((60, 60), bool)
    search[:30] = True
    sev, off = sc.classify(d, search, search, ~search, 20, CFG)
    assert off == 0.05 or abs(off - 0.05) < 1e-9
    assert sev[15, 15] == 3 and sev[21, 15] == 1
    assert (sev[10:20, 40:50] == 0).all()
    assert sev[12, 12] == sc.UNKNOWN


def test_fire_grids_share_pixels():
    a, b = (sc.fire_grid(box(x, 13, x + 100, 99), "EPSG:32632", 20, 2000) for x in (1001.0, 5557.0))
    assert a.x0 % 20 == b.x0 % 20 == 0 and a.y0 % 20 == 0
