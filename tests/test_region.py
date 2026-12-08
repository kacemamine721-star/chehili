"""The study area: ten governorates, and a forest map older than the first fire season."""

from __future__ import annotations

from chehili import cli
from chehili.settings import load_config


def test_grid_and_governorates():
    r = load_config("region")
    assert cli._grid().shape == (1296, 1068)
    assert list(r["boundaries"]["points"])[:5] == ["Jendouba", "Beja", "Le Kef", "Siliana", "Bizerte"]  # gov_id 1-5
    assert len(r["boundaries"]["points"]) == 10


def test_forest_map_is_older_than_the_first_fire_season():
    assert load_config("region")["forest"]["landcover_year"] < min(load_config("model")["labels"]["years"])
