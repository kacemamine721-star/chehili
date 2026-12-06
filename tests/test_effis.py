"""EFFIS checks on synthetic polygons (seeded, labelled test data only)."""

import json

import numpy as np
import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box, mapping  # noqa: E402

from tn_wildfire.data import effis as ef  # noqa: E402

CRS = "EPSG:32632"


def _ba():
    return gpd.GeoDataFrame(
        {
            "fire_date": pd.to_datetime(["2022-07-10", "2022-08-01"]),
            "final_date": pd.to_datetime(["2022-07-11", "2022-08-01"]),
            "area_ha": [100.0, 3.0],
        },
        geometry=[box(0, 0, 1000, 1000), box(5000, 5000, 5170, 5170)],
        crs=CRS,
    )


def test_match_hotspots_space_and_time_window():
    hot = pd.DataFrame(
        {
            "x": [500, 1300, 500, 9000],  # inside; 300 m outside (within the 375 m buffer); inside; far away
            "y": [500, 500, 500, 9000],
            "acq_datetime": pd.to_datetime(
                ["2022-07-12 13:00", "2022-07-09 01:00", "2022-07-20 13:00", "2022-08-01 13:00"], utc=True
            ),
        }
    )
    m = ef.match_hotspots(_ba(), hot, buffer_m=375, tol_days=3)
    assert m.loc[0, "n_hotspots"] == 2  # 2022-07-20 is after final_date + 3 days
    assert m.loc[0, "offset_days"] == -1
    assert m.loc[1, "n_hotspots"] == 0 and np.isnan(m.loc[1, "offset_days"])


def test_event_recall_and_size_class():
    ev = pd.DataFrame(
        {
            "x": [500, 5100, 20000],
            "y": [500, 5100, 0],
            "start": pd.to_datetime(["2022-07-10", "2022-09-01", "2022-07-10"], utc=True),
        }
    )
    rec = ef.event_recall(ev, _ba(), dist_m=1000, tol_days=3)
    assert rec.tolist() == [True, False, False]  # second event: right place, wrong date
    assert ef.size_class(pd.Series([0.5, 5, 30, 250]), [0, 5, 30, 100]).tolist() == [
        "0-5",
        "5-30",
        "30-100",
        ">=100",
    ]


def _write(path, props, geom, crs_urn=None):
    d = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": props, "geometry": geom}]}
    if crs_urn:
        d["crs"] = {"type": "name", "properties": {"name": crs_urn}}
    path.write_text(json.dumps(d), encoding="utf-8")


def test_load_both_schemas(tmp_path):
    lc_wfs = {k: "0" for k in ef.LC_COLUMNS}
    _write(
        tmp_path / "wfs.geojson",
        {"id": "7", "FIREDATE": "2022-07-10 00:00:00", "FINALDATE": "2022-07-11 00:00:00",
         "LASTUPDATE": "2022-07-12 10:00:00.5", "COUNTRY": "TN", "PROVINCE": "N.A.", "AREA_HA": "50",
         "CLASS": "FireSeason", **lc_wfs},
        mapping(box(9.0, 36.8, 9.01, 36.81)),
    )
    lc_req = {k: 0.0 for k in ef.REQUEST_COLUMNS}
    # the request export is in EPSG:3035 (approximate coordinates of northern Tunisia)
    _write(
        tmp_path / "req.geojson",
        {"id": 1, "initialdate": "2013-08-01T00:00:00", "finaldate": "2013-08-02T00:00:00Z", "area_ha": 40,
         "iso2": "TN", "admlvl1": "Jendouba", "map_source": "modis", **lc_req},
        mapping(box(4000000, 1500000, 4000800, 1500500)),
        "urn:ogc:def:crs:EPSG::3035",
    )
    a = ef.load_burnt_areas(tmp_path / "wfs.geojson", CRS, source="wfs")
    b = ef.load_burnt_areas(tmp_path / "req.geojson", CRS, source="request")
    for g in (a, b):
        assert g.crs.to_string() == CRS
        assert {"fire_date", "final_date", "area_ha", "country", "map_source", "source", "year"} <= set(g.columns)
    assert a.loc[0, "fire_date"] == pd.Timestamp("2022-07-10") and a.loc[0, "map_source"] == "wfs"
    assert b.loc[0, "fire_date"] == pd.Timestamp("2013-08-01") and b.loc[0, "map_source"] == "modis"
    assert b.loc[0, "geom_area_ha"] == pytest.approx(40.0, rel=0.05)
