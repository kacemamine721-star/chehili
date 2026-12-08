"""Public data set: only named columns, only the ten governorates, never a private source (synthetic only)."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from chehili.data import release as rl
from chehili.geo.grid import Grid
from chehili.settings import load_config


def test_events_outside_the_governorates_are_left_out():
    grid = Grid("EPSG:32632", 250.0, 500000.0, 4000000.0, 3, 1)
    t = pd.Timestamp("2020-07-01 12:00", tz="UTC")
    ev = pd.DataFrame({"event": [0, 1, 2], "start": t, "last_datetime": t, "latitude": 36.0, "longitude": 9.0,
                       "n_hotspots": 1, "frp_sum": 1.0, "duration_h": 0.0, "any_type_missing": False,
                       "month": [7, 7, 1], "cell_id": [0, 1, 2], "secret": "x"})
    out = rl.fire_events(ev, np.array([[1.0, 0.0, 2.0]]), {1: "A", 2: "B"}, np.array([[True, True, False]]), grid, [7])
    assert list(out["governorate"]) == ["A", "B"]
    assert list(out["in_forest"]) == [True, False] and list(out["in_season"]) == [True, False]
    assert list(out.columns) == [*rl.EVENTS, "geometry"]


def test_weather_keeps_land_cells_only():
    days = pd.date_range("2019-12-31", periods=3)
    v = np.arange(12, dtype=float).reshape(3, 2, 2)
    v[:, 0, 1] = np.nan  # sea
    wx = {"days": days, "lat": np.array([37.0, 36.9]), "lon": np.array([9.0, 9.1])}
    wx |= {n: v for n in rl.WEATHER if n not in ("date", "latitude", "longitude")}
    out = rl.weather_year(wx, 2020)
    assert len(out) == 6 and out.notna().all().all()
    row = out[(out["date"] == "2020-01-02") & (out["latitude"] == 36.9) & (out["longitude"] == 9.1)]
    assert row["fwi"].item() == v[2, 1, 1]


def test_private_sources_are_refused(tmp_path):
    private = load_config("release")["private"]
    assert "carte_agricole" in private
    bad, ok = tmp_path / "carte_agricole" / "a.shp", tmp_path / "a.txt"
    bad.parent.mkdir()
    bad.write_text("x")
    ok.write_text("x")
    with pytest.raises(ValueError, match="private"):
        rl.pack(tmp_path / "z.zip", {"a": ok, "b": bad}, private)
    assert not (tmp_path / "z.zip").exists()
    rl.pack(tmp_path / "z.zip", {"a": ok}, private)
    assert zipfile.ZipFile(tmp_path / "z.zip").namelist() == ["a"]


def test_steady_heat_needs_many_nights_at_one_place():
    t = pd.date_range("2020-01-01", periods=12, freq="30D", tz="UTC")
    factory = pd.DataFrame({"x": 0.0, "y": 0.0, "acq_datetime": t, "daynight": "N", "event": range(12)})
    farm = factory.assign(x=5000.0, daynight="D", event=range(12, 24))
    one_fire = factory.assign(x=9000.0, acq_datetime=t[0], event=24)
    assert rl.steady_heat(pd.concat([factory, farm, one_fire], ignore_index=True), 500, 10, 0.9) == set(range(12))
