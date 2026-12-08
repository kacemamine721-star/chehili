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


def test_water_and_neighbouring_fires_are_left_out():
    grid = sc.Grid("EPSG:32632", 20.0, 0.0, 6000.0, 300, 300)  # 6 km box
    fire = SimpleNamespace(geometry=box(2500, 2500, 3500, 3500), area_ha=100.0, effis_id="1", tier="S",
                           governorate=None,
                           fire_date=pd.Timestamp("2023-07-24"))
    other = box(3900, 2500, 4500, 3500)
    x, y = np.meshgrid(np.arange(300) * 20 + 10, 6000 - np.arange(300) * 20 - 10)
    burned = (x > 2500) & (x < 4500) & (y > 2500) & (y < 3500)  # both fires, burned ground between them
    water = y > 3700
    stack = np.stack([np.where(burned | water, 0.5, 0.0), np.zeros_like(x, float), *[np.full(x.shape, 9.0)] * 2])
    _, sev, row = sc.measure(fire, stack, water, [other], grid, CFG)
    assert (sev[water] == 0).all() and row["offset"] == 0
    assert row["scar_ha"] == 120  # its own 100 ha and the nearer half of the 40 ha between the fires
    _, _, alone = sc.measure(fire, stack, water, [], grid, CFG)
    assert alone["scar_ha"] > row["scar_ha"]


def test_flags_say_why():
    good = {"n_pre": 5, "n_post": 5, "unknown_share": 0, "offset": 0.0, "near_ring": False, "iou_effis": 0.8,
            "outside_effis_ha": 1, "effis_ha": 100, "iou_sensors": np.nan}
    t = pd.DataFrame([good, good | {"n_post": 1, "iou_sensors": 0.2}], index=[7, 3])
    assert sc.flags(t, CFG).tolist() == ["", "few images; sensors disagree"]
