"""Inputs of the ForeFire runs: hourly FFMC, fuel moisture steps, pass areas (synthetic only)."""

import numpy as np
import pandas as pd
import pytest

from chehili.spread import simulate as sim


def test_hourly_ffmc_dries_in_the_afternoon_and_wets_at_night_and_in_rain():
    dry = sim.hourly_ffmc(85.0, [35.0] * 6, [15.0] * 6, [20.0] * 6, [0.0] * 6)
    assert np.all(np.diff(dry) > 0) and dry[-1] < 101  # hot, dry, windy: the code rises
    night = sim.hourly_ffmc(92.0, [18.0] * 6, [95.0] * 6, [5.0] * 6, [0.0] * 6)
    assert np.all(np.diff(night) < 0)  # humid night: the fuel takes up water
    rain = sim.hourly_ffmc(92.0, [20.0], [80.0], [5.0], [5.0])
    assert rain[0] < 70


def test_moisture_and_code_are_the_same_scale():
    assert sim.ffmc_moisture(sim.hourly_ffmc(90.0, [21.1], [50.0], [0.0], [0.0]))[0] == pytest.approx(
        sim.ffmc_moisture(90.0), abs=0.03)
    assert sim.ffmc_moisture(101.0) == pytest.approx(0.0)


def test_fuel_table_steps_stop_at_the_moisture_of_extinction():
    pytest.importorskip("pyrothermel")
    table, moist = sim.fuel_table("SH5", (0.6, 0.9), 0.005, 0)  # SH5: dead extinction 15 %
    assert moist[0] == 0 and moist[-1] == pytest.approx(0.15) and len(table.split("\n")) == len(moist) + 1
    assert sim.moisture_index(0.071, moist) == 15  # 0.070 is the 15th step
    heat = [float(r.split(";")[5]) for r in table.split("\n")[1:]]
    assert all(np.diff(heat) < 0) and heat[-1] == pytest.approx(0.0, abs=1e-6)  # wetter burns less, none at extinction
    wetter_live, _ = sim.fuel_table("SH5", (0.9, 1.2), 0.005, 0)
    assert float(wetter_live.split("\n")[10].split(";")[5]) < heat[9]


def test_hourly_rain_from_accumulated_totals_restarts_at_one_utc():
    import pandas as pd

    t = pd.date_range("2023-07-24 22:00", periods=5, freq="h", tz="UTC")  # 22, 23, 00, 01, 02 UTC
    tp_m = np.array([0.010, 0.012, 0.015, 0.001, 0.004])  # accumulated since 00 UTC; 00 UTC holds the whole day
    np.testing.assert_allclose(sim.hourly_rain(t, tp_m), [np.nan, 2.0, 3.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        sim.hourly_rain(t[1:3], np.array([0.012, 0.005]))  # a total that falls is an error, not dry weather


def _scene(n=81):
    """Vegetated background (TOA reflectance of bands 1-7) with a hot pixel, a bright soil pixel and a water pixel."""
    rng = np.random.default_rng(0)
    base = {"1": 0.10, "2": 0.08, "3": 0.07, "4": 0.06, "5": 0.30, "6": 0.20, "7": 0.10}
    b = {k: v + rng.normal(0, 0.005, (n, n)) for k, v in base.items()}
    for k, v in {"4": 0.06, "5": 0.25, "6": 0.60, "7": 0.90}.items():
        b[k][40, 40] = v  # flaming fire
    for k, v in {"4": 0.30, "5": 0.35, "6": 0.45, "7": 0.35}.items():
        b[k][10, 10] = v  # bright bare soil
    for k, v in {"1": 0.10, "2": 0.08, "3": 0.07, "4": 0.05, "5": 0.03, "6": 0.02, "7": 0.01}.items():
        b[k][70, 70] = v  # water
    return b


def test_landsat_rules_find_the_fire_and_not_soil_or_water():
    from chehili.spread import active_fire as af

    b = _scene()
    m = af.landsat_votes(b, b, np.zeros((81, 81), bool))
    for name in ("schroeder", "murphy", "kumar_roy", "vote2"):
        assert m[name][40, 40], name
        assert not m[name][10, 10] and not m[name][70, 70], name
        assert m[name].sum() == 1, name  # nothing else on a plain vegetated background


def test_landsat_reflectance_uses_the_level1_scaling_and_the_sun():
    from chehili.spread import active_fire as af

    dn = {"7": np.array([[0.0, 20000.0]])}
    raw, ref = af.landsat_reflectance(dn, {"7": 2e-5}, {"7": -0.1}, 30.0)
    assert np.isnan(raw["7"][0, 0]) and raw["7"][0, 1] == pytest.approx(0.3)
    assert ref["7"][0, 1] == pytest.approx(0.6)  # / sin(30 degrees)


def test_sentinel2_mediterranean_rule():
    from chehili.spread import active_fire as af

    b4, b11, b12 = (np.array([v]) for v in
                    ([0.10, 0.30, 0.05, 0.05], [0.60, 0.45, 0.30, 0.20], [0.80, 0.40, 0.50, 1.20]))
    np.testing.assert_array_equal(af.hu_mediterranean(b4, b11, b12)[0], [True, False, False, True])


def test_shrub_depth_follows_the_published_equations_and_classes():
    from chehili.spread import fuels as fu

    # depth 0.5 m and 1.5 m are reached at about 353 and 642 mm/yr (their Eqs. 1-2)
    d = fu.shrub_depth_m([300, 353.0, 500, 642.5, 1000, 5000])
    assert d[0] < 0.5 <= d[1] < d[2] < 1.5 <= d[3] < d[4] and d[5] == 6
    assert list(fu.shrub_height(d)) == ["low", "medium", "medium", "high", "high", "high"]


def test_dry_summer_month_makes_the_regime_arid():
    from chehili.spread import fuels as fu

    p = np.array([[5.0, 2.0, 10.0], [80.0, 90.0, 70.0]])   # mm in June, July, August
    t = np.array([[24.0, 27.0, 27.0], [18.0, 20.0, 20.0]])  # degC
    assert fu.dry_summer(p, t).tolist() == [True, False]


def test_crosswalk_picks_open_closed_and_shrub_height():
    import pandas as pd

    from chehili.settings import load_config
    from chehili.spread import fuels as fu

    cw = load_config("spread")["fuel_models"]["crosswalk"]
    f = pd.Series(["conifer_forest", "conifer_forest", "scrub", "scrub", "orchard", None])
    m = fu.model_of(f, pd.Series([False, True, False, False, False, False]),
                    pd.Series(["low", "low", "low", "high", "low", "low"]), pd.Series(["A"] * 5 + ["H"]), cw)
    assert m.tolist() == ["SH7", "TU1", "SH2", "SH5", "GR2", "NB"]


def test_several_fuel_models_share_one_table_without_overlap():
    table, where = sim.fuel_tables(["SH7", "TU1"], (0.6, 0.9), 0.005, 2)
    idx = [int(r.split(";")[0]) for r in table.splitlines()[1:]]
    assert idx == list(range(1, len(idx) + 1))
    (o1, m1), (o2, m2) = where["SH7"], where["TU1"]
    assert o1 == 0 and o2 == len(m1) and len(idx) == len(m1) + len(m2)
    h = sim.hourly_fuel_index(np.array([0.06, 0.10]), ["SH7", "TU1"], where)
    assert h.shape == (2, 2) and h[0, 0] == sim.moisture_index(0.06, m1)
    assert h[1, 1] == o2 + sim.moisture_index(0.10, m2)


def test_glc_classes_become_fuel_models_on_a_map():
    from chehili.settings import load_config
    from chehili.spread import fuels as fu

    fm = load_config("spread")["fuel_models"]
    lc = np.array([[71, 52, 121], [12, 190, 91]])
    cls = fu.glc_fuel_class(lc, fm["glc_classes"])
    assert cls.tolist() == [["conifer_forest", "broadleaf_forest", "scrub"], ["orchard", None, "mixed_forest"]]
    closed = np.array([[False, True, False], [False, False, True]])
    height = np.array([["low", "low", "high"], ["low", "low", "low"]])
    grid = fu.model_grid(cls, closed, height, "A", fm["crosswalk"])
    assert grid.tolist() == [["SH7", "TU1", "SH5"], ["GR2", "NB", "TU5"]]


def test_fuel_map_beats_the_reference_only_on_both_counts():
    import pandas as pd

    def rows(fuel, js):
        return [{"effis_id": i, "fuel": fuel, "live_moisture": "L2", "overpass": "effis_outline", "jaccard": j,
                 "area_ratio": 1.0, "reached_edge": False, "hours": 10.0} for i, j in enumerate(js)]

    t = pd.DataFrame(rows("map", [0.5, 0.5, 0.1]) + rows("SH5", [0.4, 0.4, 0.3]))
    assert sim.beats(t, "map", "SH5", "L2")["beats"]
    t = pd.DataFrame(rows("map", [0.5, 0.1, 0.1]) + rows("SH5", [0.4, 0.4, 0.05]))  # higher median? no: 0.1 < 0.4
    assert not sim.beats(t, "map", "SH5", "L2")["beats"]
    s = sim.fuel_scores(pd.DataFrame(rows("map", [0.5, 0.5, 0.1]) + rows("SH5", [0.4, 0.4])))
    assert s.set_index("fuel")["fires"].to_dict() == {"map": 2, "SH5": 2}  # only fires every fuel ran


def test_fields_are_stubble_from_the_harvest_day_and_nothing_else_changes():
    from chehili.settings import load_config
    from chehili.spread import fuels as fu

    fm = load_config("spread")["fuel_models"]
    cls = np.array([["field", "orchard"], ["grass_steppe", None]], dtype=object)
    assert fm["harvest_from"] == [7, 1]
    before = fu.harvested(cls, pd.Timestamp("2020-06-30 23:00", tz="UTC"), fm["harvest_from"])
    after = fu.harvested(cls, pd.Timestamp("2020-07-01 01:00", tz="UTC"), fm["harvest_from"])
    assert before[0, 0] == "field" and after[0, 0] == "stubble"
    assert list(after.ravel()[1:]) == list(cls.ravel()[1:])
    grid = fu.model_grid(after, np.zeros((2, 2), bool), np.full((2, 2), "low"), "A", fm["crosswalk"])
    assert grid.tolist() == [["GR2", "GR2"], ["GR4", fu.NB]]  # the map drawn after the harvest
