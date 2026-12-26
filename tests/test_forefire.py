"""ForeFire through the pipeline's own `run_fire`, on synthetic landscapes (synthetic only). Each run is in a fresh
process, as in `chehili forefire`, because a second ForeFire instance in one process keeps the first one's state
(D-051). These tests pin down what the runs rely on, so that a new ForeFire version cannot change it silently:
wind direction, upslope only, array orientation (unburnable land), hourly moisture and the stop before the edge.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("pyforefire")
import pandas as pd  # noqa: E402
import shapely  # noqa: E402

from chehili.spread import fuels as fu  # noqa: E402
from chehili.spread import simulate as sim  # noqa: E402

W, S, RES, N = 500000.0, 4000000.0, 40.0, 100  # 4 x 4 km domain, 40 m cells
TABLE, MOIST = sim.fuel_table("SH5", (0.6, 0.9), 0.005, 2)  # SH5 at moisture steps, live moisture of scenario L2


def _case(hours: float, u: float = 0.0, v: float = 0.0, altitude=None, burnable=None, fuel=None, times=None):
    """A fire started as a 200 m wide square at the centre; `fuel`: moisture index of each hour (default 6 %)."""
    n_hours = int(np.ceil(hours)) + 1
    c = W + N * RES / 2, S + N * RES / 2
    start = shapely.box(c[0] - 100, c[1] - 100, c[0] + 100, c[1] + 100)
    return {
        "params": {"model": "RothermelAndrews2018", "spatialIncrement": 2, "minimalPropagativeFrontDepth": 20,
                   "perimeterResolution": 20, "relax": 0.5, "minSpeed": 0, "wind_cell_m": 250.0},
        "fuel_table": TABLE, "west": W, "south": S, "res": RES,
        "altitude": np.zeros((N, N)) if altitude is None else altitude,
        "burnable": np.ones((N, N), bool) if burnable is None else burnable,
        "start_nodes": sim.front_nodes(start, 20),
        "hours": {"t": np.arange(n_hours) * 3600.0, "u": np.full(n_hours, u), "v": np.full(n_hours, v),
                  "fuel": np.full(n_hours, sim.moisture_index(0.06, MOIST)) if fuel is None else np.asarray(fuel)},
        "times": times or [hours * 3600.0],
    }


def _run(*cases, workers: int = 1):
    """Areas (shapely) at the requested times of each case, every case in a fresh process, as `chehili forefire`."""
    with ThreadPoolExecutor(workers) as ex:
        jobs = [ex.submit(sim.run_isolated, c) for c in cases]
        return [[shapely.from_wkt(o["wkt"]) for o in j.result(timeout=600)["passes"]] for j in jobs]


def test_more_runs_than_workers_all_finish_and_an_error_comes_back():
    """The old pool (one task per worker process) could hang with idle workers (D-071)."""
    cases = [_case(0.5, u=u) for u in (0.0, 0.5, 1.0, 1.5, 2.0)]
    areas = _run(*cases, workers=2)
    assert len(areas) == 5 and areas[0][0].area < areas[-1][0].area  # results in submission order
    with pytest.raises(KeyError):
        _run({k: v for k, v in cases[0].items() if k != "times"})


def _extent(area) -> dict:
    x0, y0, x1, y1 = area.bounds
    cx, cy = W + N * RES / 2, S + N * RES / 2
    return {"east": x1 - cx, "west": cx - x0, "north": y1 - cy, "south": cy - y0}


def test_fire_runs_with_the_wind_and_keeps_growing():
    (one, two), = _run(_case(2, u=1.0, times=[3600.0, 7200.0]))
    e1, e2 = _extent(one), _extent(two)
    assert e1["east"] > 2 * e1["west"] and e2["east"] > e1["east"] and two.area > one.area


def test_slope_speeds_the_fire_upslope_only_and_rows_run_south_to_north():
    ramp = np.repeat(np.arange(N)[:, None] * RES * 0.3, N, axis=1)  # 30 % slope, rising with the row index
    (up,), (down,) = _run(_case(1, altitude=ramp), _case(1, altitude=ramp[::-1]))
    assert _extent(up)["north"] > 1.5 * _extent(up)["south"]  # row 0 is the south edge: uphill is north
    assert _extent(down)["south"] > 1.5 * _extent(down)["north"]


def test_unburnable_land_stops_the_fire_where_the_array_says():
    burnable = np.ones((N, N), bool)
    burnable[:, N // 2 + 5:] = False  # columns run west to east: no fuel from 200 m east of the centre
    (area,), = _run(_case(3, u=1.0, burnable=burnable))
    assert _extent(area)["east"] < 200 + 2 * RES
    assert _extent(area)["west"] > 150  # the rest of the fire is still alive


def test_moisture_changes_the_rate_hour_by_hour():
    wet, dry = sim.moisture_index(0.12, MOIST), sim.moisture_index(0.04, MOIST)
    cases = [_case(2, u=0.3, fuel=[f1, f2, f2]) for f1, f2 in ((wet, wet), (wet, dry), (dry, dry))]
    (a_wet,), (a_swap,), (a_dry,) = _run(*cases)
    assert a_wet.area < a_swap.area < a_dry.area


@pytest.mark.parametrize(("wind", "dead", "live"),
                         [(1.0, 0.06, (0.6, 0.9)), (3.0, 0.10, (0.9, 1.2)), (2.0, 0.04, (0.3, 0.6))])
def test_spread_rate_matches_the_published_fuel_model(wind, dead, live):
    """Head fire rate on flat ground against pyrothermel (BehavePlus core) with the full SH5 (10 h and live fuel)."""
    import pyrothermel as pr

    table, moist = sim.fuel_table("SH5", live, 0.005, 2)
    c = _case(1, u=wind, fuel=[sim.moisture_index(dead, moist)] * 2, times=[600.0, 1200.0])
    c["fuel_table"] = table
    (a, b), = _run(c)
    forefire = (b.bounds[2] - a.bounds[2]) / 10.0  # m/min
    ms = pr.MoistureScenario(dead, dead + 0.01, dead + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing("SH5"), ms, wind * 3.6, wind_input_mode="direct_midflame")
    reference = run.run_surface_fire_in_direction_of_max_spread()["spread_rate"] * 1000 / 60
    assert forefire == pytest.approx(reference, rel=0.08)


def test_fronts_stop_before_the_domain_edge():
    (area,), = _run(_case(6, u=3.0))
    assert 125 - 3 * RES < W + N * RES - area.bounds[2] < 125 + 3 * RES  # the band that does not burn


WIND = {"sheltered_models": ["TU1", "TU2", "TU5", "TL3"], "canopy": {"cover": 0.7, "height_m": 10, "crown_ratio": 0.5}}


@pytest.mark.parametrize("code", ["SH2", "SH5", "SH7", "GR2", "GR4", "GR7", "TU1", "TU5"])
def test_wind_factor_of_each_fuel_model_is_the_published_one(code):
    """Andrews (2012) as in pyrothermel: the same rate from the 10 m wind and from our mid-flame wind (D-069)."""
    import pyrothermel as pr

    ms, kmh, c = pr.MoistureScenario(0.06, 0.07, 0.08, 0.6, 0.9), 20.0, WIND["canopy"]
    canopy = {"canopy_cover": c["cover"], "canopy_height": c["height_m"], "canopy_ratio": c["crown_ratio"]}
    trees = canopy if code in WIND["sheltered_models"] else dict.fromkeys(canopy, 0.0)
    model = pr.FuelModel.from_existing(code)
    rates = [pr.PyrothermelRun(model, ms, w, wind_input_mode=mode, **t).run_surface_fire_in_direction_of_max_spread()
             ["spread_rate"] for w, mode, t in ((kmh, "ten_meter", trees),
                                                (kmh * fu.wind_factor(code, WIND), "direct_midflame", {}))]
    assert rates[1] == pytest.approx(rates[0], rel=0.02)


def test_open_forest_canopy_is_refused_as_sheltered():
    with pytest.raises(ValueError, match="5 %"):
        fu.wind_factor("TU1", {**WIND, "canopy": {"cover": 0.2, "height_m": 10, "crown_ratio": 0.5}})


def test_wind_grid_gives_each_cell_its_fuel_and_unburnable_cells_their_neighbour():
    g = sim.wind_grid(np.array([[0, 0, -1, -1, 1]]), [0.3, 0.5])
    assert g[0, 0] == 0.3 and g[0, 2] == 0.3 and g[0, 3] == 0.5 and g[0, 4] == 0.5
    with pytest.raises(ValueError, match="nothing burns"):
        sim.wind_grid(np.full((2, 2), -1), [0.3])


@pytest.mark.parametrize("wind", [1.0, 2.0])
def test_two_wind_factors_in_one_domain_of_more_than_64_cells(wind):
    """Same fuel everywhere, 10 m wind to the east, factor 0.5 in the north half and 0.2 in the south half: the head of
    each half runs at the rate pyrothermel gives for its own mid-flame wind (layer of 100 x 100 cells, D-069)."""
    import pyrothermel as pr

    factor = np.full((N, N), 0.2)
    factor[N // 2:] = 0.5  # rows south to north
    c = _case(1, u=wind / 0.5, times=[1200.0, 2400.0])
    c["wind_factor"] = factor
    half = shapely.box(W, S + N * RES / 2 + 60, W + N * RES, S + N * RES)
    other = shapely.box(W, S, W + N * RES, S + N * RES / 2 - 60)
    (a, b), = _run(c)
    for side, f in ((half, 0.5), (other, 0.2)):
        rate = (b.intersection(side).bounds[2] - a.intersection(side).bounds[2]) / 20.0
        ms = pr.MoistureScenario(0.06, 0.07, 0.08, 0.6, 0.9)
        run = pr.PyrothermelRun(pr.FuelModel.from_existing("SH5"), ms, wind / 0.5 * f * 3.6,
                                wind_input_mode="direct_midflame")
        published = run.run_surface_fire_in_direction_of_max_spread()["spread_rate"] * 1000 / 60
        assert rate == pytest.approx(published, rel=0.12)


def test_wind_layer_follows_the_hour():
    """Wind to the east for an hour, then to the west: the head changes side."""
    c = _case(2, times=[3600.0, 7200.0])
    c["hours"]["u"] = np.array([1.5, -1.5, -1.5])
    (a, b), = _run(c)
    ea, eb = _extent(a), _extent(b)
    assert ea["east"] > 2 * ea["west"] and eb["west"] - ea["west"] > 2 * (eb["east"] - ea["east"])


@pytest.mark.parametrize("code", ["SH2", "SH7", "TU1", "GR2", "GR4"])
def test_every_crosswalk_model_matches_its_published_rate(code):
    """The equivalent one-class fuel (D-055) holds for the models of the crosswalk (D-062), not only SH5."""
    import pyrothermel as pr

    wind, dead, live = 2.0, 0.06, (0.6, 0.9)
    ms = pr.MoistureScenario(dead, dead + 0.01, dead + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing(code), ms, wind * 3.6, wind_input_mode="direct_midflame")
    reference = run.run_surface_fire_in_direction_of_max_spread()["spread_rate"] * 1000 / 60
    minutes = float(np.clip(60.0 / reference, 10, 60))  # long enough for the front to move well beyond its 20 m steps
    table, moist = sim.fuel_table(code, live, 0.005, 2)
    c = _case(2, u=wind, fuel=[sim.moisture_index(dead, moist)] * 3, times=[600.0, 600.0 + 60 * minutes])
    c["fuel_table"] = table
    (a, b), = _run(c)
    forefire = (b.bounds[2] - a.bounds[2]) / minutes  # m/min
    assert forefire == pytest.approx(reference, rel=0.08)


def test_fuel_map_cell_by_cell_and_table_indices_far_from_one():
    """Fuel per cell (D-063): east half SH7, west half TU1 (late in a table of several models), no wind, flat. The fire
    runs farther east than west, by about the ratio of their published rates; cells of model -1 do not burn."""
    codes = ["GR2", "GR4", "GR7", "SH2", "SH5", "SH7", "TU1"]
    table, where = sim.fuel_tables(codes, (0.6, 0.9), 0.005, 2)
    models = np.full((N, N), codes.index("TU1"))
    models[:, N // 2:] = codes.index("SH7")
    models[: N // 4] = -1  # south quarter does not burn
    c = _case(3, fuel=sim.hourly_fuel_index(np.full(4, 0.06), codes, where), times=[3600.0, 10800.0])
    c["fuel_table"], c["models"] = table, models
    assert c["hours"]["fuel"].max() > 150
    (a, b), = _run(c)
    e = _extent(b)
    assert e["east"] - 100 > 3 * (e["west"] - 100)  # growth beyond the 200 m start square
    assert b.bounds[1] >= S + N / 4 * RES - 2 * RES  # stops at the unburnable quarter


@pytest.mark.parametrize("code", ["SH5", "SH7", "TU1", "TU5", "GR2", "GR4", "GR7"])
def test_no_moisture_step_stops_the_front(code):
    """At extinction the rate is zero and a ForeFire front stops for ever (D-066): the rate has a floor of 2 m/h."""
    table, moist = sim.fuel_table(code, (0.6, 0.9), 0.005, 2)
    free, _ = sim.fuel_table(code, (0.6, 0.9), 0.005, 0)
    heat, unfloored = (np.array([float(r.split(";")[5]) for r in x.splitlines()[1:]]) for x in (table, free))
    assert unfloored[-1] == 0 and heat[-1] == heat.min() > 0  # wetter than extinction: the last row, still creeping
    assert sim.moisture_index(0.9, moist) == len(heat) == len(moist)
    kept = unfloored >= heat.min()
    assert np.array_equal(heat[kept], unfloored[kept])  # nothing else changes


@pytest.mark.parametrize("damp", [1, 3, 9])
def test_fire_starts_again_after_damp_hours(damp):
    wet, dry = sim.moisture_index(0.30, MOIST), sim.moisture_index(0.08, MOIST)
    times = [3600.0 * h for h in range(1, damp + 4)]
    areas, = _run(_case(damp + 3, u=0.2, fuel=[wet] * damp + [dry] * 4, times=times))
    a = [x.area for x in areas]
    assert a[damp] - a[damp - 1] > 0.2 * a[0]  # the first dry hour
    if damp > 1:  # an hour in the damp spell grows less than a tenth of a dry hour
        assert 0 <= a[damp - 1] - a[damp - 2] < 0.1 * (a[damp + 2] - a[damp + 1])


def _table():
    """Two fires, two fuels, one pass early and two in the 9-15 h band; fire b's fast fuel is at the edge."""
    rows = []
    for fid, edge in (("a", False), ("b", True)):
        for fuel, ratio, j, g in (("slow", 1.0, 0.5, 0.2), ("fast", 4.0, 0.2, 0.1)):
            for h in (1.0, 10.0, 11.0):
                rows.append({"effis_id": fid, "fuel": fuel, "live_moisture": "L2", "overpass": int(h), "hours": h,
                             "jaccard": j if h < 11 else 0.0, "growth_jaccard": g, "area_ratio": ratio,
                             "reached_edge": edge and fuel == "fast" and h > 5, "stalled": False})
    return pd.DataFrame(rows)


def test_band_scores_count_each_fire_once_and_flag_the_edge():
    s = sim.band_scores(_table(), [[0, 3], [3, 9], [9, 15]])
    assert set(zip(s["from_h"], s["to_h"], strict=True)) == {(0, 3), (9, 15)}  # no pass at 3-9 h: no row
    fast = s[(s["fuel"] == "fast") & (s["from_h"] == 9)].iloc[0]
    assert fast["fires"] == 2 and fast["jaccard_median"] == 0.2  # the first pass of the band only
    assert fast["too_large_share"] == 1 and fast["at_edge_share"] == 0.5
    c = sim.band_compare(_table(), ("slow", "L2"), ("fast", "L2"), [[0, 3], [9, 15]], 0.1)
    assert [x["comparable"] for x in c] == [True, False] and c[0]["better_share"] == 1


def test_pass_scores_take_the_start_out_of_the_growth():
    start, obs = shapely.box(0, 0, 100, 100), shapely.box(0, 0, 200, 100)
    s = sim.pass_scores(start, obs, start, start.area / 1e4)  # a fire that does not spread
    assert s["jaccard"] == 0.5 and s["growth_jaccard"] == 0 and s["stalled"]
    s = sim.pass_scores(obs, obs, start, start.area / 1e4)
    assert s["growth_jaccard"] == 1 and not s["stalled"]


def test_test_fires_are_refused():
    fires = pd.DataFrame({"effis_id": [1, 2], "role": ["calibration", "test"]})
    with pytest.raises(ValueError, match="kept for the gate"):
        sim.refuse_test_fires(fires)
    sim.refuse_test_fires(fires, allowed=True)
    sim.refuse_test_fires(fires[fires["role"] == "calibration"])


def test_rate_factor_scales_the_spread_rate():
    """D-072: every rate of the table times the factor; the head fire then runs at half the speed with 0.5."""
    cases = [_case(1, u=2.0, times=[600.0, 1200.0]), {**_case(1, u=2.0, times=[600.0, 1200.0]), "rate_factor": 0.5}]
    (a1, b1), (a2, b2) = _run(*cases)
    assert (b2.bounds[2] - a2.bounds[2]) == pytest.approx(0.5 * (b1.bounds[2] - a1.bounds[2]), rel=0.1)


def test_rate_factor_keeps_the_effect_of_the_wind():
    """D-097: a small factor must not lower ForeFire's wind cap. The fire with factor 0.2 is, after five times the time,
    the fire with factor 1, and it still runs faster in more wind."""
    fast = _case(1, u=5.0, times=[600.0, 1200.0])
    slow = {**_case(2, u=5.0, times=[3000.0, 6000.0]), "rate_factor": 0.2}
    less = {**_case(2, u=2.5, times=[3000.0, 6000.0]), "rate_factor": 0.2}
    (a1, b1), (a2, b2), (a3, b3) = _run(fast, slow, less, workers=3)
    assert a2.area == pytest.approx(a1.area, rel=0.02) and b2.area == pytest.approx(b1.area, rel=0.02)
    assert (b2.bounds[2] - a2.bounds[2]) > 1.5 * (b3.bounds[2] - a3.bounds[2])


def test_arrival_times_follow_the_front():
    """D-073: points east of the start are reached later the farther they are; the start at 0; never reached: inf."""
    c = W + N * RES / 2, S + N * RES / 2
    pts = np.array([[c[0], c[1]], [c[0] + 300, c[1]], [c[0] + 600, c[1]], [c[0], c[1] + 1500]])
    case = {**_case(2, u=1.0, times=[3600.0, 7200.0]), "arrival_xy": pts}
    with ThreadPoolExecutor(1) as ex:
        res = ex.submit(sim.run_isolated, case).result(timeout=600)
    t = res["arrival_s"]
    area1 = shapely.from_wkt(res["passes"][0]["wkt"])
    assert t[0] == 0 and 0 < t[1] < t[2] and np.isinf(t[3])
    assert (t[1] <= 3600) == area1.contains(shapely.Point(pts[1]))  # agrees with the area at the first pass

