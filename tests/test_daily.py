"""Daily danger: day assignment, block means, rolling windows and the within-month day score (synthetic only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from chehili.danger import daily as dd
from chehili.geo.grid import Grid


def test_night_detection_belongs_to_the_day_before():
    s = pd.Series(pd.to_datetime(["2023-07-25 01:10", "2023-07-25 12:20"], utc=True))
    assert dd.danger_day(s, 6).dt.strftime("%m-%d").tolist() == ["07-24", "07-25"]


def test_blocks_average_forest_cells_only():
    g = Grid("EPSG:32632", 250.0, 0.0, 2000.0, 8, 8)
    mask = np.zeros((8, 8), bool)
    mask[0, 0] = mask[1, 1] = mask[7, 7] = True
    v = np.full((8, 8), 99.0)
    v[0, 0], v[1, 1], v[7, 7] = 1.0, 3.0, 5.0
    b = dd.make_blocks(g, mask, {"v": v}, 4)
    assert b.cells.tolist() == [2, 1] and b.static["v"].tolist() == [2.0, 5.0]
    np.testing.assert_allclose(b.xy, [[500, 1500], [1500, 500]])
    assert b.index.tolist() == [[0, -1], [-1, 1]]


def test_rolling_uses_past_days_only():
    a = np.arange(1.0, 6.0)[:, None]
    np.testing.assert_allclose(dd.rolling(a, 3, "sum")[:, 0], [np.nan, np.nan, 6, 9, 12])


def test_days_since_counts_from_the_last_event():
    e = np.array([False, True, False, False, True, False])
    np.testing.assert_allclose(dd.days_since(e), [np.nan, 0, 1, 2, 0, 1])


def test_when_auc_is_half_for_a_score_that_does_not_change():
    fire, group = np.array([True, False, False, False, True]), np.array([0, 0, 0, 1, 1])
    np.testing.assert_allclose(dd.when_auc(np.ones(5), fire, group), [0.5, 0.5])
    np.testing.assert_allclose(dd.when_auc(np.array([3.0, 1, 4, 1, 2]), fire, group), [0.5, 1.0])
