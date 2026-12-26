"""Public data set: only named columns, only the ten governorates, never a private source (synthetic only)."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

from chehili.data import firms as fm
from chehili.data import release as rl
from chehili.geo.grid import Grid
from chehili.settings import load_config


def test_events_outside_the_governorates_are_left_out():
    grid = Grid("EPSG:32632", 250.0, 500000.0, 4000000.0, 3, 1)
    t = pd.Timestamp("2020-07-01 12:00", tz="UTC")
    ev = pd.DataFrame({"event": [0, 1, 2], "start": t, "last_datetime": t, "latitude": 36.0,
                       "longitude": [9.0, 9.1, 9.2], "scan_km": 0.6, "track_km": 0.8,
                       "n_hotspots": 1, "frp_sum": 1.0, "duration_h": 0.0, "any_type_missing": False,
                       "month": [7, 7, 1], "cell_id": [0, 1, 2], "secret": "x"})
    out = rl.fire_events(ev, np.array([[1.0, 0.0, 2.0]]), {1: "A", 2: "B"}, np.array([[True, True, False]]), grid, [7])
    assert list(out["governorate"]) == ["A", "B"]
    assert list(out["in_forest"]) == [True, False] and list(out["in_season"]) == [True, False]
    assert list(out.columns) == [*rl.EVENTS, "geometry"]
    assert list(out["location_error_m"]) == [500, 500]  # half the diagonal of a 600 x 800 m pixel
    assert list(out["fire_id"]) == ["20200701T1200_36.000_9.000", "20200701T1200_36.000_9.200"]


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


def _hot() -> pd.DataFrame:
    """Synthetic detections: fire A (three pixels in its first minute, two of equal strength, one a day later),
    fire B far away in the same minute, fire C at the place of A ten days later."""
    t = pd.Timestamp("2020-07-01 12:05", tz="UTC")
    day = pd.Timedelta(days=1)
    rows = [("A", t, 36.0041, 9.0, 5.0, 0.4), ("A", t, 36.0011, 9.0, 5.0, 0.5), ("A", t, 36.0071, 9.0, 1.0, 0.6),
            ("A", t + day, 36.0011, 9.0, 99.0, 0.7), ("B", t, 36.5, 9.5, 2.0, 0.8),
            ("C", t + 10 * day, 36.0011, 9.0, 3.0, 0.4)]
    d = pd.DataFrame(rows, columns=["fire", "acq_datetime", "latitude", "longitude", "frp", "scan"])
    d["x"], d["y"] = Grid("EPSG:32632", 250.0, 0.0, 0.0, 1, 1).to_xy(d["longitude"], d["latitude"])
    return d.assign(track=0.4, satellite="N", type_missing=False)


def _named(hot: pd.DataFrame) -> pd.DataFrame:
    """Detections with both names, grouped from scratch in the order of the rows."""
    event = fm.group_events(hot["x"].to_numpy(), hot["y"].to_numpy(), hot["acq_datetime"])
    ev = fm.summarise_events(hot, event, strongest_first=True).set_index("event")
    ids = fm.fire_ids(ev["start"], ev["latitude"], ev["longitude"])
    return hot.assign(event=event, fire_id=ids.loc[event].to_numpy())


def test_fire_ids_do_not_depend_on_row_order_and_ties_go_south():
    hot = _hot()
    want = {"A": "20200701T1205_36.001_9.000", "B": "20200701T1205_36.500_9.500", "C": "20200711T1205_36.001_9.000"}
    for seed in range(8):
        d = _named(hot.sample(frac=1, random_state=seed))
        assert dict(zip(d["fire"], d["fire_id"], strict=True)) == want  # A and C: same place, two fires
        assert d.groupby("fire")["fire_id"].nunique().eq(1).all()


def test_a_fire_id_used_twice_stops_the_build():
    t = pd.Series(pd.to_datetime(["2020-07-01 12:05"] * 2, utc=True))
    with pytest.raises(ValueError, match="used twice"):
        fm.fire_ids(t, pd.Series([36.00012, 36.00013]), pd.Series([9.0, 9.0]))


def test_id_survival_tells_kept_moved_and_gone():
    hot = _hot().sort_values("acq_datetime", kind="stable")
    full = _named(hot)
    late = _named(hot[hot["fire"] != "A"])  # A is unknown: the numbers shift, the ids do not
    assert fm.id_survival(full, late, "fire_id") == {"fires": 2, "kept": 2, "moved": 0, "gone": 0}
    assert fm.id_survival(full, late, "event") == {"fires": 2, "kept": 0, "moved": 1, "gone": 1}
    cut = _named(hot[~((hot["fire"] == "A") & (hot["acq_datetime"] == hot["acq_datetime"].min()))])
    # A lost its first pass
    assert fm.id_survival(full, cut, "fire_id") == {"fires": 3, "kept": 2, "moved": 0, "gone": 1}


def test_the_location_error_belongs_to_the_pixel_of_the_published_point():
    hot = _named(_hot())
    ev = fm.summarise_events(hot.drop(columns="event"), hot["event"].to_numpy(), strongest_first=True)
    out = rl.first_pixels(ev, hot).merge(hot[["event", "fire"]].drop_duplicates(), on="event").set_index("fire")
    assert out["scan_km"].to_dict() == {"A": 0.5, "B": 0.8, "C": 0.4}  # A: the southern one of the two strongest pixels
    np.testing.assert_allclose(rl.location_error_m(out["scan_km"], out["track_km"])["B"], 500 * 0.8 ** 0.5)
    with pytest.raises(ValueError, match="first detection"):
        rl.first_pixels(ev, hot[hot["fire"] != "B"])


def test_every_detection_carries_the_id_of_its_fire():
    hot = _named(_hot()).assign(confidence="n", daynight="D", source="synthetic")
    ids = hot[hot["fire"] != "C"][["event", "fire_id"]].drop_duplicates()  # C is not published
    d = rl.detections(hot, ids)
    assert list(d.columns) == list(rl.DETECTIONS) and len(d) == 5 and set(d["fire_id"]) == set(ids["fire_id"])


def test_a_published_version_is_never_rebuilt(tmp_path, monkeypatch):
    from chehili import cli

    class Settings:  # an empty folder: a broken guard must not reach the real release
        release_dir = outputs_dir = tmp_path

    cfg = {**load_config("release"), "version": "0.1"}
    assert "0.1" in cfg["published"]
    monkeypatch.setattr(cli, "get_settings", Settings)
    monkeypatch.setattr(cli, "load_config", lambda name: cfg)
    monkeypatch.setattr(cli, "_grid", lambda: None)
    with pytest.raises(cli.typer.BadParameter, match="published"):
        cli.release(trial=False)
    assert not list(tmp_path.iterdir())
