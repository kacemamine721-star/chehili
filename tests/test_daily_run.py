"""Daily danger end to end on synthetic weather (seeded, labelled test data only): the real `Daily` data object and
`run` (forward chaining, every scorer, the benchmark), with fires planted on dry, windy days. Checks that every test
year is scored by models trained on earlier years only (the run refuses otherwise), that the planted weather rule is
found on the day of the fire (`when_auc`), and that the benchmark compares every candidate with the same XGBoost.
"""

import numpy as np
import pandas as pd
import pytest

from chehili.danger import daily as dd
from chehili.geo.grid import Grid
from chehili.settings import load_config
from tests.fixtures import synthetic as syn

YEARS = list(range(2015, 2020))
SEASON = [5, 6, 7, 8, 9, 10]


def _weather(grid: Grid, days: pd.DatetimeIndex, rng) -> dict:
    """3 x 4 ERA5-like cells over the grid; FWI driven by a smooth random dryness, the other variables noise."""
    lon0, lat0 = grid.to_lonlat(np.array([grid.x0]), np.array([grid.y0]))
    lat, lon = lat0[0] + np.array([0.05, -0.05, -0.15]), lon0[0] + np.array([-0.05, 0.05, 0.15, 0.25])
    n, shape = len(days), (len(days), len(lat), len(lon))
    dry = np.cumsum(rng.normal(size=shape), axis=0)
    dry = (dry - pd.DataFrame(dry.reshape(n, -1)).rolling(20, min_periods=1).mean().to_numpy().reshape(shape))
    season = np.sin(np.pi * (days.dayofyear.to_numpy() - 60) / 300).clip(0)[:, None, None]
    wx = {k: rng.normal(size=shape).astype("float32") for k in dd.WEATHER if k not in ("fwi_7d", "rain_30d", "t2m_7d")}
    wx["fwi"] = (20 * season + 4 * dry).clip(0).astype("float32")
    wx["t2m_c"], wx["rh_pct"] = 20 + 10 * season + rng.normal(size=shape), 60 - 20 * season + rng.normal(size=shape)
    wx["rain24_mm"] = rng.exponential(1.0, size=shape) * (rng.random(shape) < 0.2)
    wx["wind_max_kmh"] = 20 + 5 * rng.normal(size=shape)
    return {"days": days, "lat": lat, "lon": lon, **wx}


@pytest.fixture(scope="module")
def daily(tmp_path_factory):
    rng = np.random.default_rng(syn.SEED)
    grid = Grid("EPSG:32632", 250.0, 500000.0, 4100000.0, 60, 48)  # a whole number of 1 km blocks
    cube = tmp_path_factory.mktemp("cube")
    syn.write_cube(grid, cube, YEARS, [4, 5, 6, 7, 8, 9])
    mask = np.zeros(grid.shape, bool)
    mask[4:44, 4:56] = True
    layers = {k: rng.normal(size=grid.shape) for k in dd.STATIC}
    blocks = dd.make_blocks(grid, mask, layers, 4)
    days = pd.date_range(f"{YEARS[0] - 1}-10-01", f"{YEARS[-1]}-12-31")
    data = dd.Daily(grid, blocks, _weather(grid, days, rng), cube, range(YEARS[0], YEARS[-1] + 1), SEASON)
    # planted rule: a block-day in season burns with a probability that rises with its FWI
    use = np.flatnonzero(days.month.isin(SEASON) & (days.year >= YEARS[0]))
    fwi = data.wx["fwi"][use][:, data.cell]  # (days, blocks)
    p = 4e-4 * np.exp((fwi - fwi.mean()) / fwi.std())
    d, b = np.nonzero(rng.random(p.shape) < p)
    fires = pd.DataFrame({"block": b, "day": use[d], "n_hotspots": rng.integers(1, 8, len(b))})
    cfg = {**load_config("danger")["daily"], "years": [YEARS[0], YEARS[-1]], "first_test_year": 2017,
           "xgb": {**load_config("danger")["daily"]["xgb"], "n_estimators": 60}, "drop_groups": {}}
    cfg["benchmark"] = {**cfg["benchmark"], "rf": {**cfg["benchmark"]["rf"], "n_estimators": 40},
                        "mlp": {**cfg["benchmark"]["mlp"], "max_iter": 50}}
    return data, fires, cfg


def test_every_test_year_is_scored_from_earlier_years_with_the_planted_rule_found(daily):
    data, fires, cfg = daily
    rows, calib = dd.run(data, fires, SEASON, cfg)
    assert sorted(rows["test_year"].unique()) == [2017, 2018, 2019]
    when = rows[rows["metric"] == "when_auc"].groupby("scorer")["value"].mean()
    assert when["fwi"] > 0.6 and when["xgb"] > 0.6, when  # the day of the fire stands out by its weather
    assert when["climatology"] == pytest.approx(0.5)  # a map that does not change by day cannot pick the day
    assert set(calib["scorer"]) == {"additive", "xgb", "xgb_no_history"}


def test_benchmark_scores_every_candidate_on_the_same_samples(daily):
    data, fires, cfg = daily
    plain, _ = dd.run(data, fires, SEASON, cfg)
    bench, _ = dd.run(data, fires, SEASON, cfg, bench=True)
    assert {"logistic", "rf", "hgb", "mlp", "xgb_windows", "xgb_weekday", "xgb"} <= set(bench["scorer"])
    key = ["test_year", "metric", "scorer"]
    same = plain[plain["scorer"].isin(["xgb", "fwi", "climatology"])].merge(bench, on=key, suffixes=("", "_b"))
    np.testing.assert_allclose(same["value"], same["value_b"])  # same samples, same XGBoost, same scores
