"""Inputs of the ForeFire runs: hourly FFMC, fuel moisture steps, pass areas (synthetic only)."""

import numpy as np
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
    pytest.importorskip("pyforefire")
    table, moist = sim.fuel_table(5, 0.005)  # SH5: extinction 15 %
    assert moist[0] == 0 and moist[-1] == pytest.approx(0.15) and len(table.split("\n")) == len(moist) + 1
    assert sim.moisture_index(0.071, moist) == 15  # 0.070 is the 15th step


def test_hourly_rain_from_accumulated_totals_restarts_at_one_utc():
    import pandas as pd

    t = pd.date_range("2023-07-24 22:00", periods=5, freq="h", tz="UTC")  # 22, 23, 00, 01, 02 UTC
    tp_m = np.array([0.010, 0.012, 0.015, 0.001, 0.004])  # accumulated since 00 UTC; 00 UTC holds the whole day
    np.testing.assert_allclose(sim.hourly_rain(t, tp_m), [np.nan, 2.0, 3.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        sim.hourly_rain(t[1:3], np.array([0.012, 0.005]))  # a total that falls is an error, not dry weather
