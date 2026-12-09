"""Fire progressions from VIIRS overpasses (synthetic data only)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from chehili.spread import progression as pg

CFG = {"min_area_ha": 200, "min_wildland_pct": 50, "buffer_m": 375, "days_before": 1, "days_after": 3,
       "overpass_gap_min": 30, "growth_share": 0.05,
       "tiers": {"A": {"growth_steps": 4, "seen_share": 0.6}, "B": {"growth_steps": 2, "seen_share": 0.3}}}


def _hot(rows):
    h = pd.DataFrame(rows, columns=["x", "y", "acq_datetime", "satellite"])
    h["acq_datetime"] = pd.to_datetime(h["acq_datetime"], utc=True)
    return h.assign(scan=1.0, track=1.0, frp=10.0)


def test_overpasses_split_by_satellite_and_gap_and_keep_row_order():
    t = pd.Series(["2026-07-22 12:00", "2026-07-22 01:00", "2026-07-22 12:01", "2026-07-22 12:10"])
    ids = pg.overpass_id(t, pd.Series(["N", "N", "N", "N20"]), 30)
    np.testing.assert_array_equal(ids, [1, 0, 1, 2])


def test_progression_accumulates_inside_the_perimeter_only():
    per = box(0, 0, 3000, 1000)  # 300 ha, three 1 km pixels
    hot = _hot([(500, 500, "2026-07-22 12:00", "N"), (1500, 500, "2026-07-23 01:00", "N"),
                (1500, 500, "2026-07-23 12:00", "N"), (3500, 500, "2026-07-24 01:00", "N")])
    s = pg.progression(per, hot, 30)
    assert s["seen_ha"].tolist() == pytest.approx([100, 200, 200, 200])  # repeat and outside pixels add nothing
    q = pg.quality(s, 300, CFG)
    assert (q["growth_steps"], q["tier"], q["n_overpasses"]) == (2, "B", 4)


def test_role_follows_the_year_and_small_or_farmland_fires_are_left_out():
    land = {c: 0.0 for c in pg.WILDLAND}
    ba = gpd.GeoDataFrame(
        [{"effis_id": str(i), "country": "TN", "fire_date": pd.Timestamp(f"{y}-07-22"),
          "final_date": pd.Timestamp(f"{y}-07-23"), "area_ha": a, **land, "lc_conifer_pct": w,
          "geometry": box(0, 0, 3000, 1000)}
         for i, (y, a, w) in enumerate([(2025, 300, 90), (2026, 300, 90), (2026, 100, 90), (2026, 300, 10)])],
        crs="EPSG:32632")
    hot = _hot([(500, 500, "2026-07-22 12:00", "N")])
    fires, steps, dets = pg.build(ba, hot, CFG, [2026])
    assert fires.set_index("effis_id")["role"].to_dict() == {"0": "calibration", "1": "test"}
    assert fires.set_index("effis_id")["n_overpasses"].to_dict() == {"0": 0, "1": 1}  # other year not matched
    assert len(steps) == 1
    assert dets[["effis_id", "overpass"]].values.tolist() == [["1", 0]]  # the detection behind the step


def test_detections_redraw_the_steps():
    per = box(0, 0, 3000, 1000)
    hot = _hot([(500, 500, "2026-07-22 12:00", "N"), (1500, 500, "2026-07-22 12:10", "N20"),
                (2500, 500, "2026-07-23 01:00", "N"), (2500, 500, "2026-07-23 01:05", "N")])
    s = pg.progression(per, hot, 30)
    d = pg.with_overpass(hot, 30)
    assert d.groupby("overpass").size().tolist() == s["n_detections"].tolist()
    assert d.groupby("overpass")["satellite"].first().tolist() == s["satellite"].tolist()
