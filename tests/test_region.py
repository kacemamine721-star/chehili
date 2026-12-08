"""Region configs: `extends`, and the old grid as an exact subset of the ten-governorate grid."""

from __future__ import annotations

from chehili import cli
from chehili.settings import get_settings, load_config


def test_north10_contains_the_five_governorate_grid():
    old, new = load_config("region"), load_config("region_north10")
    assert (new["grid"]["x0"], new["grid"]["y0"], new["grid"]["cell"]) == (424000, 4155000, 250)
    assert new["grid"]["width"] >= old["grid"]["width"] and new["grid"]["height"] >= old["grid"]["height"]
    assert list(new["boundaries"]["points"].items())[:5] == list(old["boundaries"]["points"].items())
    assert new["forest"]["landcover_year"] < 2012  # before the first fire season (D-025)
    assert "landcover_year" not in old["forest"]  # the submitted version keeps its definition


def test_north10_model_changes_only_the_region_and_forward():
    old, new = load_config("model"), load_config("model_north10")
    assert {k for k in new if new[k] != old.get(k)} == {"version", "interim_subdir", "region", "forward"}


def test_each_region_has_its_own_data_folder(monkeypatch):
    root = get_settings().data_dir
    assert cli._data("cube") == root / "cube"
    monkeypatch.setitem(cli._STATE, "model_config", "model_north10")
    assert cli._data("cube") == root / "north10" / "cube"
    assert cli._shared("raw") == root / "raw"
    assert cli._grid().shape == (1296, 1068)
