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
TABLE, MOIST = sim.fuel_table(5, 0.005)  # SH5 at moisture steps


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


def test_fronts_stop_half_a_wind_cell_before_the_domain_edge():
    (area,), = _run(_case(6, u=3.0))
    gap = W + N * RES - area.bounds[2]
    assert WIND_CELL / 2 - 3 * RES < gap < WIND_CELL / 2 + 3 * RES
