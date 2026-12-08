"""Forward chaining: folds follow time, training never reaches the test year, year-level summary
(synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chehili.models import forward as fw


def test_folds_only_use_earlier_years():
    folds = fw.make_folds(list(range(2012, 2027)), 2016, 2025)
    assert [t for _, t in folds] == list(range(2016, 2026))
    assert all(max(tr) == t - 1 and min(tr) == 2012 for tr, t in folds)
    with pytest.raises(ValueError, match="missing"):
        fw.make_folds([2012, 2014, 2015, 2016], 2015, 2016)
    with pytest.raises(ValueError, match="earlier"):
        fw.make_folds([2015, 2016], 2015, 2016)


def test_past_fire_density_peaks_at_the_past_fire_including_zero_distance():
    fires = np.array([[0.0, 0.0]])
    cells = np.array([[0.0, 0.0], [5000.0, 0.0], [50000.0, 0.0], [0.0, 0.0]])
    p = fw.past_fire_density(fires, np.array([7]), cells, np.array([7, 7, 7, 1]), 5000)
    np.testing.assert_allclose(p, [1.0, np.exp(-0.5), 0.0, 0.0])


def test_training_that_reaches_the_test_year_is_refused():
    leak = pd.DataFrame({"year": [2015, 2016], "label": [0, 1], "a": [0.0, 1.0]})
    cfg = {"seed": 42, "evaluation": {"top_shares": [0.1]}, "screening": {"max_abs_r": 0.8}}
    with pytest.raises(AssertionError, match="2016"):
        fw.run([([2015], 2016)], lambda *_: leak, lambda _: leak, lambda c: c, ["a"], cfg, [], 1, {}, 5000)


def test_summary_is_fire_weighted_and_paired():
    rows = []
    for year, n, model, ref in [(2016, 10, 0.8, 0.7), (2017, 30, 0.6, 0.5)]:
        for s, v in [("rf", model), *((r, ref) for r in fw.REFERENCES)]:
            rows.append({"test_year": year, "n_fire": n, "variant": "full", "scorer": s,
                         "metric": "roc_auc", "value": v})
    s = fw.summarise(pd.DataFrame(rows), 500, 42).set_index("scorer")
    assert s.loc["rf", "mean"] == pytest.approx(0.65)  # (10 x 0.8 + 30 x 0.6) / 40
    # the years differ a lot but the paired difference is constant
    assert s.loc["rf", "vs_month_only_lo"] == pytest.approx(0.1)
    assert s.loc["rf", "vs_month_only_hi"] == pytest.approx(0.1)
    assert s.loc["rf", "lo"] == pytest.approx(0.6)


def test_fire_history_uses_earlier_years_only():
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [9e4, 0.0]])
    years = np.array([2012, 2014, 2013])
    h = fw.fire_history(xy, years, np.zeros((4, 2)), np.array([2012, 2013, 2014, 2015]), 5000)
    assert np.isnan(h[0])  # no history yet
    np.testing.assert_allclose(h[1:], [1 / 1, 1 / 2, 2 / 3])  # the 2014 fire counts from 2015 on
