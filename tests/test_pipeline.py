"""Unit tests on synthetic fixtures only (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.fixtures import synthetic as syn
from chehili.data.firms import drop_heat_sources, filter_hotspots, group_events, summarise_events
from chehili.features import extract as fx
from chehili.features import sampling as fs
from chehili.features.screening import screen
from chehili.geo.grid import read_raster, write_raster
from chehili.models.evaluate import f1_optimal_threshold, point_metrics
from chehili.models.train import make_model

YEARS = [2020, 2021, 2022, 2023, 2024]
SEASON = [5, 6, 7, 8, 9, 10]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("cube")
    grid = syn.small_grid()
    syn.write_cube(grid, d, YEARS, [4, 5, 6, 7, 8, 9])
    events, hot = syn.planted_events(grid, d, YEARS, SEASON, per_month=12)
    return grid, d, events, hot


def test_grid_roundtrip(tmp_path):
    grid = syn.small_grid()
    r, c = np.array([0, 10, 49]), np.array([0, 20, 59])
    assert np.array_equal(grid.rowcol_from_id(grid.cell_id(r, c))[0], r)
    x, y = grid.center_xy(r, c)
    assert np.array_equal(grid.rowcol(x, y)[1], c)
    a = np.arange(2 * 50 * 60, dtype="float32").reshape(2, 50, 60)
    a[0, 0, 0] = np.nan
    write_raster(tmp_path / "t.tif", grid, a, ["a", "b"], cog=False)
    b, names = read_raster(tmp_path / "t.tif", grid)
    assert names == ["a", "b"] and np.isnan(b[0, 0, 0]) and b[1, 5, 5] == a[1, 5, 5]


def test_group_events_space_and_time():
    x = np.array([0.0, 800.0, 1600.0, 5000.0, 0.0])
    y = np.zeros(5)
    t = pd.to_datetime(["2022-07-01", "2022-07-02", "2022-07-03", "2022-07-01", "2022-07-10"], utc=True)
    lab = group_events(x, y, pd.Series(t), 1000.0, 2.0)
    assert lab[0] == lab[1] == lab[2]  # chained within 1 km / 2 days (transitive)
    assert len({lab[0], lab[3], lab[4]}) == 3  # far away / too late


def test_filter_hotspots_type_and_confidence():
    df = pd.DataFrame({"confidence": ["n", "h", "l", "nominal"], "type": [0, 2, 0, np.nan]})
    out = filter_hotspots(df)
    assert len(out) == 2 and out["type_missing"].tolist() == [False, True]


def test_drop_heat_sources_by_distance():
    hot = pd.DataFrame({"x": [0.0, 499.0, 501.0], "y": [0.0, 0.0, 0.0]})
    src = [{"name": "plant", "lon": 0.0, "lat": 0.0, "radius_m": 500}]
    assert drop_heat_sources(hot, src, lambda lon, lat: (lon, lat))["x"].tolist() == [501.0]
    assert len(drop_heat_sources(hot, [], None)) == 3


def test_event_location_does_not_depend_on_row_order():
    t = pd.to_datetime(["2021-07-01 12:00"] * 3 + ["2021-07-02 01:00"], utc=True)
    hot = pd.DataFrame({"acq_datetime": t, "latitude": [1.0, 2.0, 3.0, 4.0], "longitude": 9.0, "x": 0.0, "y": 0.0,
                        "satellite": "N", "frp": [5.0, 8.0, 8.0, 99.0], "type_missing": False})
    for seed in range(10):  # strongest pixel of the first overpass; equal power: the southern one
        ev = summarise_events(hot.sample(frac=1, random_state=seed), np.zeros(4, int), strongest_first=True)
        assert ev["latitude"].tolist() == [2.0] and ev["n_hotspots"].tolist() == [4]


def test_predictor_month_is_previous_month():
    py, pm = fs.predictor_month(pd.Series([2022, 2023]), pd.Series([1, 7]))
    assert py.tolist() == [2021, 2023] and pm.tolist() == [12, 6]


def test_sampling_rules(world):
    grid, d, events, hot = world
    static, names = read_raster(d / "static_250m.tif", grid)
    mask = fs.forest_cells(static, names, 0.5)
    fires = fs.fire_samples(events, mask, grid, SEASON)
    neg = fs.nonfire_samples(fires, mask, hot.to_numpy(), grid, SEASON, 2, 0.0, seed=42)
    neg2 = fs.nonfire_samples(fires, mask, hot.to_numpy(), grid, SEASON, 2, 0.0, seed=42)
    pd.testing.assert_frame_equal(neg, neg2)  # deterministic
    assert (neg.groupby("year").size() == 2 * fires.groupby("year").size()).all()  # 1:2 per year
    assert not neg.duplicated(["cell_id", "year", "month"]).any()
    r, c = grid.rowcol_from_id(neg["cell_id"].to_numpy())
    assert mask[r, c].all()  # forest only
    far = fs.nonfire_samples(fires.head(5), mask, hot.to_numpy(), grid, SEASON, 2, 300.0, seed=42)
    fx_, fy_ = grid.center_xy(*grid.rowcol_from_id(far["cell_id"].to_numpy()))
    dmin = np.min(
        np.hypot(fx_[:, None] - hot["x"].to_numpy()[None], fy_[:, None] - hot["y"].to_numpy()[None]), axis=1
    )
    assert (dmin >= 300).all()  # buffer respected


def test_extract_uses_previous_month(world):
    grid, d, events, _ = world
    static, names = read_raster(d / "static_250m.tif", grid)
    s = pd.DataFrame({"cell_id": [int(grid.cell_id(10, 10))], "year": [2022], "month": [7], "label": [1]})
    df = fx.extract(s, grid, static, names, d)
    june, cn = read_raster(d / "cube_2022_06.tif", grid)
    assert df["vpd"].iloc[0] == pytest.approx(june[cn.index("vpd"), 10, 10])
    s.loc[0, "month"] = 11  # needs October stack, which does not exist -> must fail, never invent
    with pytest.raises(FileNotFoundError):
        fx.extract(s, grid, static, names, d)


def test_screening_drops_correlated():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.1, size=500), "c": rng.normal(size=500)})
    kept, drops = screen(df, ["a", "b", "c"], 0.8)
    assert len(kept) == 2 and "c" in kept and len(drops) == 1


def test_threshold_and_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    m = point_metrics(y, p, 0.5)
    assert m["confusion"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert f1_optimal_threshold(y, p) == pytest.approx(0.35)


def test_pipeline_recovers_planted_signal(world):
    """Train 2020-2023, test 2024: the models must find that previous-month vpd drives fires."""
    grid, d, events, hot = world
    static, names = read_raster(d / "static_250m.tif", grid)
    mask = fs.forest_cells(static, names, 0.5)
    fires = fs.fire_samples(events, mask, grid, SEASON)
    neg = fs.nonfire_samples(fires, mask, np.empty((0, 2)), grid, SEASON, 2, 0.0, seed=42)
    df = fx.extract(pd.concat([fires, neg], ignore_index=True), grid, static, names, d)
    feats = fx.predictor_columns(names, [c for c in df.columns if c in syn.MONTHLY_BANDS], [])
    tr, te = df[df.year < 2024], df[df.year == 2024]
    from sklearn.metrics import roc_auc_score

    for name in ["rf", "xgb", "mlp"]:
        m = make_model(name, 42, {"n_estimators": 100} if name != "mlp" else {"hidden_layer_sizes": [16]})
        m.fit(tr[feats], tr["label"])
        auc = roc_auc_score(te["label"], m.predict_proba(te[feats])[:, 1])
        assert auc > 0.7, (name, auc)


def test_nrt_used_only_after_sp_archive(tmp_path):
    from chehili.data.firms import load_hotspots

    base = {
        "latitude": 36.7,
        "longitude": 8.7,
        "acq_time": 1200,
        "satellite": "N",
        "confidence": "n",
        "type": 0,
    }
    sp = pd.DataFrame(
        [
            {**base, "acq_date": "2024-07-01", "source": "VIIRS_SNPP_SP"},
            {**base, "acq_date": "2024-08-31", "latitude": 37.0, "source": "VIIRS_SNPP_SP"},  # archive end
        ]
    )
    nrt = pd.DataFrame(
        [
            {**base, "acq_date": "2024-07-01", "source": "VIIRS_SNPP_NRT"},  # duplicate of SP
            {
                **base,
                "acq_date": "2024-07-05",
                "satellite": "N21",
                "source": "VIIRS_NOAA21_NRT",
            },  # inside SP period
            {
                **base,
                "acq_date": "2024-09-03",
                "satellite": "N21",
                "source": "VIIRS_NOAA21_NRT",
            },  # after SP end
        ]
    )
    sp.to_csv(tmp_path / "sp.csv", index=False)
    nrt.to_csv(tmp_path / "nrt.csv", index=False)
    df = load_hotspots([tmp_path / "sp.csv", tmp_path / "nrt.csv"])
    assert df["acq_date"].tolist() == ["2024-07-01", "2024-08-31", "2024-09-03"]
    assert df["source"].tolist() == ["VIIRS_SNPP_SP", "VIIRS_SNPP_SP", "VIIRS_NOAA21_NRT"]
