"""`baseline.py`, shipped with the data set, must define the scores and models as the pipeline does (synthetic rows)."""

import numpy as np
import pandas as pd
import pytest

from chehili.danger import daily as dd
from chehili.data import baseline as bl
from chehili.models.evaluate import capture_at_top, within_month_auc


@pytest.fixture
def rows():
    rng = np.random.default_rng(42)
    n = 3000
    d = pd.DataFrame({"date": pd.Timestamp("2015-07-01") + pd.to_timedelta(rng.integers(0, 30, n), unit="D"),
                      "fwi": rng.gamma(4, 8, n), "log_history": rng.normal(-5, 1, n),
                      "log_forest": np.log(rng.integers(1, 17, n)),
                      "elevation": rng.normal(400, 100, n)})
    d["doy"] = d["date"].dt.dayofyear
    d["label"] = (rng.random(n) < 0.02 * np.exp(d["log_history"] + 5) * d["fwi"] / 30).astype(int)
    d["weight"] = np.where(d["label"] == 1, 1.0, 50.0)
    return d


def test_scores_are_those_of_the_pipeline(rows):
    y, w, p, day = (rows[k].to_numpy() for k in ("label", "weight", "fwi", "date"))
    assert bl.capture(y, p, w, 0.05) == capture_at_top(y, p, w, 0.05)
    assert bl.where_auc(y, p, w, day) == pytest.approx(within_month_auc(y, p, w, day))
    group, fire = np.repeat(np.arange(100), 30), np.tile(np.arange(30) == 7, 100)
    assert np.array_equal(bl.when_auc(p, fire, group), dd.when_auc(p, fire, group))


def test_models_are_those_of_the_pipeline(rows):
    cfg = {"xgb": {"n_estimators": 20, "max_depth": 3}, "seed": 42,
           "xgb_columns": ["doy", "elevation", "fwi", "log_history"]}
    months = pd.DataFrame({"date": rows["date"][:50], "is_fire": True})
    found = bl.models(rows, months, lambda d: d["fwi"], cfg)
    cols = ["log_history", "log_forest", "fwi", "doy"]
    ref = dd.additive_model().fit(rows[cols], rows["label"]).predict_proba(rows[cols])[:, 1]
    assert np.allclose(found["additive"](rows), ref)

    def undone(p):
        return p / 50 / (p / 50 + 1 - p)

    same = dd.blend(lambda d: undone(found["xgb"](d)), lambda d: undone(found["additive"](d)))(rows)
    assert np.allclose(found["blend"](rows), dd._logit(same))


def test_2026_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(bl.pd, "read_parquet", lambda *a, **k: pd.DataFrame({"date": pd.to_datetime(["2012-05-01"])}))
    monkeypatch.setattr(bl, "load_weather", lambda *a: None)
    (tmp_path / "baseline.json").write_text('{"season_months": [5]}')
    with pytest.raises(SystemExit, match="2026"):
        bl.run(tmp_path, [2026])
