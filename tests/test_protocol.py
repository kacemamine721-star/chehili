"""Susceptibility and spread protocol rules: same-split buffer, month matching, panel == extract,
population metrics, Monte Carlo sensitivity, FIRMS archive clipping, fuel moisture formulas,
Rothermel GSA (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from tests.fixtures import synthetic as syn
from tn_wildfire.data import firms as fm
from tn_wildfire.features import extract as fx
from tn_wildfire.features import sampling as fs
from tn_wildfire.features.panel import ForestPanel
from tn_wildfire.geo.grid import read_raster
from tn_wildfire.models import evaluate as ev
from tn_wildfire.models import sensitivity_mc as smc
from tn_wildfire.spread import moisture as mo

YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
SEASON = [5, 6, 7, 8, 9, 10]
SPLITS = [[2020, 2021, 2022, 2023], [2024, 2025]]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("protocol")
    grid = syn.small_grid()
    syn.write_cube(grid, d, YEARS, [4, 5, 6, 7, 8, 9])
    events, _ = syn.planted_events(grid, d, YEARS, SEASON, per_month=4)
    static, names = read_raster(d / "static_250m.tif", grid)
    mask = fs.forest_cells(static, names, 0.5)
    fires = fs.fire_samples(events, mask, grid, SEASON)
    hot = events[["x", "y", "year"]].copy()
    return {"dir": d, "grid": grid, "static": static, "names": names, "mask": mask, "fires": fires, "hot": hot}


def test_split_buffer_ignores_other_split_hotspots(world):
    g, hot, fires = world["grid"], world["hot"], world["fires"]
    neg = fs.nonfire_by_split(fires, world["mask"], hot, g, SEASON, 2, 500, 42, SPLITS, scope="split")
    for years in SPLITS:
        n = neg[neg["year"].isin(years)]
        r, c = g.rowcol_from_id(n["cell_id"].to_numpy())
        xy = np.c_[g.center_xy(r, c)]
        own = hot[hot["year"].isin(years)][["x", "y"]].to_numpy()
        assert cKDTree(own).query(xy)[0].min() >= 500  # buffer kept from own split
    # training negatives may sit near test-year hotspots: the test years were not used to place them
    tr = neg[neg["year"].isin(SPLITS[0])]
    r, c = g.rowcol_from_id(tr["cell_id"].to_numpy())
    test_hot = hot[hot["year"].isin(SPLITS[1])][["x", "y"]].to_numpy()
    assert cKDTree(test_hot).query(np.c_[g.center_xy(r, c)])[0].min() < 500
    # counts: ratio x fires per year
    assert (neg.groupby("year").size() == 2 * fires.groupby("year").size()).all()


def test_scope_all_reproduces_p6(world):
    g, hot, fires = world["grid"], world["hot"], world["fires"]
    a = fs.nonfire_by_split(fires, world["mask"], hot, g, SEASON, 2, 500, 42, SPLITS, scope="all")
    b = fs.nonfire_samples(fires, world["mask"], hot[["x", "y"]].to_numpy(), g, SEASON, 2, 500, 42)
    pd.testing.assert_frame_equal(a, b)


def test_month_matching_and_no_fire_duplicates(world):
    fires = world["fires"].copy()
    fires.loc[:, "month"] = np.where(np.arange(len(fires)) % 4 == 0, 7, 8)  # fires only in Jul / Aug
    neg = fs.nonfire_by_split(fires, world["mask"], world["hot"], world["grid"], SEASON, 2, 0, 42, SPLITS,
                              scope="split", month_matching=True)
    assert set(neg["month"]) <= {7, 8}
    keys = set(zip(fires["cell_id"], fires["year"], fires["month"], strict=True))
    assert not any(k in keys for k in zip(neg["cell_id"], neg["year"], neg["month"], strict=True))


def test_panel_equals_extract(world):
    s = pd.concat(
        [world["fires"], fs.nonfire_samples(world["fires"], world["mask"], np.empty((0, 2)), world["grid"],
                                            SEASON, 1, 0, 1)],
        ignore_index=True,
    )
    a = fx.extract(s, world["grid"], world["static"], world["names"], world["dir"])
    p = ForestPanel(world["grid"], world["mask"], world["static"], world["names"], world["dir"])
    b = p.frame(s)
    cols = [c for c in a.columns if c in b.columns]
    assert set(a.columns) == set(b.columns)
    np.testing.assert_allclose(
        a[cols].select_dtypes("number").to_numpy(float), b[cols].select_dtypes("number").to_numpy(float)
    )


def test_population_frame_and_metrics(world):
    p = ForestPanel(world["grid"], world["mask"], world["static"], world["names"], world["dir"])
    pop = p.population(world["fires"], [2024], SEASON, 0.25, 42)
    n_fire = int(world["fires"].query("year == 2024").shape[0])
    assert pop["label"].sum() == n_fire
    est_total = pop["weight"].sum()
    assert abs(est_total - len(p) * len(SEASON)) / (len(p) * len(SEASON)) < 0.05
    y, w = pop["label"].to_numpy(), pop["weight"].to_numpy()
    period = (pop["year"] * 100 + pop["month"]).to_numpy()
    m = ev.population_metrics(y, pop["vpd"].to_numpy(), w, period, [0.1])
    assert m["roc_auc"] > 0.7 and m["within_month_auc"] > 0.7  # planted vpd signal
    assert 0 < m["capture_top10"] <= 1
    r = ev.population_metrics(y, np.random.default_rng(0).random(len(y)), w, period, [0.1])
    assert abs(r["roc_auc"] - 0.5) < 0.15
    # a score that only knows the month has no within-month skill
    month_score = pop["month"].to_numpy(float) + 0.0
    assert ev.within_month_auc(y, month_score, w, period) == pytest.approx(0.5)


def test_capture_at_top():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.arange(10, 0, -1).astype(float)  # first rows highest
    assert ev.capture_at_top(y, p, np.ones(10), 0.1) == 0.5
    assert ev.capture_at_top(y, p, np.ones(10), 0.5) == 1.0


def test_sensitivity_mc_paired_reference(world):
    p = ForestPanel(world["grid"], world["mask"], world["static"], world["names"], world["dir"])
    fires = world["fires"]
    tr_f, te_f = fires[fires["year"] <= 2023], fires[fires["year"] >= 2024]
    neg_te = fs.nonfire_samples(te_f, world["mask"], np.empty((0, 2)), world["grid"], SEASON, 2, 0, 7)
    tests = {
        "case_control": p.frame(pd.concat([te_f, neg_te], ignore_index=True)),
        "population": p.population(fires, [2024, 2025], SEASON, 0.3, 42),
    }
    feats = ["vpd", "t2m", "slope"]

    def build(factor, level, seed):
        neg = fs.nonfire_samples(tr_f, world["mask"], np.empty((0, 2)), world["grid"], SEASON, int(level),
                                 0, seed)
        return p.frame(pd.concat([tr_f, neg], ignore_index=True)), feats, (level, seed)

    runs = smc.run(build, {"ratio": [1, 2]}, {"ratio": 2}, tests, ["rf"],
                   {"rf": {"n_estimators": 20}}, n_seeds=3, seed=42)
    s = smc.summarise(runs)
    ref = s[s["is_reference"]]
    assert np.allclose(ref["delta"], 0) and not ref["significant"].any()
    assert set(s["metric"]) >= {"roc_auc", "pr_auc", "within_month_auc", "capture_top10"}
    assert (s["n_seeds"] == 3).all()


def test_clip_bbox():
    df = pd.DataFrame({"longitude": [8.0, 9.5, 12.0], "latitude": [36.0, 36.5, 36.5]})
    out = fm.clip_bbox(df, (8.5, 35.0, 10.0, 37.5))
    assert out["longitude"].tolist() == [9.5]


def test_moisture_formulas():
    # NFDRS EMC regimes; values computed from Simard (1968) coefficients
    assert mo.emc_simard(30.0, 30.0) == pytest.approx(2.22749 + 0.160107 * 30 - 0.01478 * 86, rel=1e-9)
    assert mo.emc_simard(25.0, 5.0) == pytest.approx(0.03229 + 0.281073 * 5 - 0.000578 * 5 * 77, rel=1e-9)
    d = mo.dead_fuel_moisture(np.array([35.0]), np.array([20.0]))
    assert d["m10h"][0] - d["m1h"][0] == pytest.approx(1.0)
    assert mo.relative_humidity(np.array([20.0]), np.array([20.0]))[0] == pytest.approx(100.0)
    # drier air -> drier fuel
    assert mo.emc_simard(35.0, 15.0) < mo.emc_simard(25.0, 60.0)


def test_rothermel_gsa_small():
    pytest.importorskip("pyrothermel")
    pytest.importorskip("SALib")
    from tn_wildfire.spread import gsa

    rng = np.random.default_rng(0)
    spec = {
        "wind_10m_kmh": {"dist": "empirical"},
        "m1h_pct": {"dist": "empirical"},
        "slope_deg": {"dist": "empirical"},
        "wind_adjustment": {"dist": "uniform", "min": 0.1, "max": 0.5},
        "live_herb_pct": {"dist": "uniform", "min": 30, "max": 120},
        "live_woody_pct": {"dist": "uniform", "min": 50, "max": 150},
        "load_factor": {"dist": "uniform", "min": 0.5, "max": 1.5},
        "depth_factor": {"dist": "uniform", "min": 0.5, "max": 1.5},
    }
    emp = {"wind_10m_kmh": rng.gamma(4, 4, 300), "m1h_pct": rng.uniform(3, 15, 300),
           "slope_deg": rng.uniform(0, 30, 300)}
    factors = gsa.build_factors(spec, emp)
    m = gsa.SurfaceFire("SH5")
    x = {f.name: f.transform(np.full(4, 0.5)) for f in factors}
    x["wind_10m_kmh"] = np.array([0.0, 10.0, 20.0, 40.0])
    ros = m.run(x)["spread_rate_m_min"]
    assert np.all(np.diff(ros) > 0)  # spread rate increases with wind
    sob = gsa.sobol(m, factors, 64, ["spread_rate_m_min"], 42)
    st = sob.set_index("factor")["ST"]
    assert st["wind_10m_kmh"] > st["slope_deg"]  # wind dominates slope over these ranges
