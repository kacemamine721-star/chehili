"""ForeFire through the pipeline's own `run_fire`, on synthetic landscapes (synthetic only). Each run is in a fresh
process, as in `chehili forefire`, because a second ForeFire instance in one process keeps the first one's state
(D-051). These tests pin down what the runs rely on, so that a new ForeFire version cannot change it silently:
wind direction, upslope only, array orientation (unburnable land), hourly moisture and the stop before the edge.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

pytest.importorskip("pyforefire")
import shapely  # noqa: E402

from chehili.spread import simulate as sim  # noqa: E402

W, S, RES, N = 500000.0, 4000000.0, 40.0, 100  # 4 x 4 km domain, 40 m cells
WIND_CELL = 250.0
TABLE, MOIST = sim.fuel_table("SH5", (0.6, 0.9), 0.005)  # SH5 at moisture steps, live moisture of scenario L2


def _case(hours: float, u: float = 0.0, v: float = 0.0, altitude=None, burnable=None, fuel=None, times=None):
    """A fire started as a 200 m wide square at the centre; `fuel`: moisture index of each hour (default 6 %)."""
    n_hours = int(np.ceil(hours)) + 1
    c = W + N * RES / 2, S + N * RES / 2
    start = shapely.box(c[0] - 100, c[1] - 100, c[0] + 100, c[1] + 100)
    return {
        "params": {"model": "RothermelAndrews2018", "spatialIncrement": 2, "minimalPropagativeFrontDepth": 20,
                   "perimeterResolution": 20, "relax": 0.5, "minSpeed": 0, "wind_cell_m": WIND_CELL},
        "fuel_table": TABLE, "west": W, "south": S, "res": RES,
        "altitude": np.zeros((N, N)) if altitude is None else altitude,
        "burnable": np.ones((N, N), bool) if burnable is None else burnable,
        "start_nodes": sim.front_nodes(start, 20),
        "hours": {"t": np.arange(n_hours) * 3600.0, "u": np.full(n_hours, u), "v": np.full(n_hours, v),
                  "fuel": np.full(n_hours, sim.moisture_index(0.06, MOIST)) if fuel is None else np.asarray(fuel)},
        "times": times or [hours * 3600.0],
    }


def _run(*cases):
    """Areas (shapely) at the requested times of each case, every case in a fresh process."""
    with ProcessPoolExecutor(1, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
        return [[shapely.from_wkt(o["wkt"]) for o in ex.submit(sim.run_fire, c).result()] for c in cases]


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

    table, moist = sim.fuel_table("SH5", live, 0.005)
    c = _case(1, u=wind, fuel=[sim.moisture_index(dead, moist)] * 2, times=[600.0, 1200.0])
    c["fuel_table"] = table
    (a, b), = _run(c)
    forefire = (b.bounds[2] - a.bounds[2]) / 10.0  # m/min
    ms = pr.MoistureScenario(dead, dead + 0.01, dead + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing("SH5"), ms, wind * 3.6, wind_input_mode="direct_midflame")
    reference = run.run_surface_fire_in_direction_of_max_spread()["spread_rate"] * 1000 / 60
    assert forefire == pytest.approx(reference, rel=0.08)


def test_fronts_stop_half_a_wind_cell_before_the_domain_edge():
    (area,), = _run(_case(6, u=3.0))
    gap = W + N * RES - area.bounds[2]
    assert WIND_CELL / 2 - 3 * RES < gap < WIND_CELL / 2 + 3 * RES


@pytest.mark.parametrize("code", ["SH2", "SH7", "TU1", "GR2", "GR4"])
def test_every_crosswalk_model_matches_its_published_rate(code):
    """The equivalent one-class fuel (D-055) holds for the models of the crosswalk (D-062), not only SH5."""
    import pyrothermel as pr

    wind, dead, live = 2.0, 0.06, (0.6, 0.9)
    ms = pr.MoistureScenario(dead, dead + 0.01, dead + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing(code), ms, wind * 3.6, wind_input_mode="direct_midflame")
    reference = run.run_surface_fire_in_direction_of_max_spread()["spread_rate"] * 1000 / 60
    minutes = float(np.clip(60.0 / reference, 10, 60))  # long enough for the front to move well beyond its 20 m steps
    table, moist = sim.fuel_table(code, live, 0.005)
    c = _case(2, u=wind, fuel=[sim.moisture_index(dead, moist)] * 3, times=[600.0, 600.0 + 60 * minutes])
    c["fuel_table"] = table
    (a, b), = _run(c)
    forefire = (b.bounds[2] - a.bounds[2]) / minutes  # m/min
    assert forefire == pytest.approx(reference, rel=0.08)


def test_fuel_map_cell_by_cell_and_table_indices_far_from_one():
    """Fuel per cell (D-063): east half SH7, west half TU1 (late in a table of several models), no wind, flat. The fire
    runs farther east than west, by about the ratio of their published rates; cells of model -1 do not burn."""
    codes = ["GR2", "GR4", "GR7", "SH2", "SH5", "SH7", "TU1"]
    table, where = sim.fuel_tables(codes, (0.6, 0.9), 0.005)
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
