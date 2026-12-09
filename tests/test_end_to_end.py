"""End to end on a synthetic world (seeded, labelled test data only): the real commands `events` -> `samples` ->
`forward` run through the CLI on FIRMS files made from planted fires, with the real configs except a small grid and
fewer years. Checks what a reader of the results relies on, not how the code is written:
- the planted fires come back as events in the right cells;
- every sample takes its predictors from the month before;
- no test year is predicted by a model that saw it or a later year;
- the models find the planted rule (fires follow the previous month's vpd) and beat the reference that cannot see it.
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from chehili.geo.grid import read_raster, write_raster
from chehili.settings import ROOT, get_settings, load_config
from tests.fixtures import synthetic as syn

YEARS = list(range(2016, 2022))
SEASON = [5, 6, 7, 8, 9, 10]


def _configs(dst, grid):
    shutil.copytree(ROOT / "configs", dst)
    region = yaml.safe_load((dst / "region.yaml").read_text(encoding="utf-8"))
    region["grid"] = {"crs": grid.crs, "cell": grid.cell, "x0": grid.x0, "y0": grid.y0,
                      "width": grid.width, "height": grid.height}
    region["forest"] = {"landcover_year": None, "min_fraction": 0.5}
    region["heat_sources"] = []
    (dst / "region.yaml").write_text(yaml.safe_dump(region), encoding="utf-8")
    model = yaml.safe_load((dst / "model.yaml").read_text(encoding="utf-8"))
    model["labels"] = {"firms_files": [{"glob": "synthetic_SP.csv"}], "years": YEARS}
    model["baseline_models"] = {"rf": {"n_estimators": 40}, "xgb": {"n_estimators": 40},
                                "mlp": {"hidden_layer_sizes": [16], "max_iter": 300}}
    model["forward"].update({"first_test_year": 2019, "last_test_year": 2021, "n_draws": 1, "bootstrap": 200,
                             "drop_groups": {"fire_history": ["past_fires"]}})
    (dst / "model.yaml").write_text(yaml.safe_dump(model), encoding="utf-8")


def _firms_file(path, grid, events):
    """One SP detection at the centre of each planted start cell, at noon of the start day."""
    lon, lat = grid.to_lonlat(events["x"].to_numpy(), events["y"].to_numpy())
    pd.DataFrame({
        "latitude": lat, "longitude": lon, "acq_date": events["start"].dt.strftime("%Y-%m-%d"), "acq_time": 1200,
        "satellite": "N", "confidence": "h", "type": 0, "frp": 10.0, "scan": 0.4, "track": 0.4, "version": "2",
        "source": "VIIRS_SNPP_SP",
    }).to_csv(path, index=False)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    grid = syn.small_grid()
    data, outputs = root / "data", root / "outputs"
    syn.write_cube(grid, data / "cube", YEARS, [4, 5, 6, 7, 8, 9, 10])
    rng = np.random.default_rng(syn.SEED)
    write_raster(data / "cube" / "distances_250m.tif", grid, rng.normal(size=(1, *grid.shape)).astype("float32"),
                 ["dist_road_m"], cog=False)
    # 4 fires a month: far enough apart in time that the 2-day grouping keeps them apart
    planted, _ = syn.planted_events(grid, data / "cube", YEARS, SEASON, per_month=4)
    planted["start"] = [pd.Timestamp(y, m, 1 + 7 * (k % 4), tz="UTC")
                        for k, (y, m) in enumerate(zip(planted["year"], planted["month"], strict=True))]
    (data / "raw" / "firms").mkdir(parents=True)
    _firms_file(data / "raw" / "firms" / "synthetic_SP.csv", grid, planted)
    _configs(root / "configs", grid)

    mp = pytest.MonkeyPatch()
    for k, v in {"DATA_DIR": data, "OUTPUTS_DIR": outputs, "CONFIGS_DIR": root / "configs"}.items():
        mp.setenv(f"CHEHILI_{k}", str(v))
    get_settings.cache_clear()
    load_config.cache_clear()
    from chehili.cli import app

    runner = CliRunner()
    for command in ("events", "samples", "forward"):
        res = runner.invoke(app, [command])
        assert res.exit_code == 0, (command, res.output, res.exception)
    yield {"grid": grid, "data": data, "outputs": outputs, "planted": planted}
    mp.undo()
    get_settings.cache_clear()
    load_config.cache_clear()


def test_planted_fires_come_back_as_events(chain):
    ev = pd.read_parquet(chain["data"] / "interim" / "events.parquet")
    planted = chain["planted"]
    assert len(ev) == len(planted)
    assert set(ev["cell_id"]) == set(planted["cell_id"])


def test_samples_take_the_predictors_of_the_month_before(chain):
    s = pd.read_parquet(chain["data"] / "interim" / "samples.parquet")
    assert set(s["label"]) == {0, 1}
    grid = chain["grid"]
    for _, r in s.groupby("label").head(5).iterrows():
        py, pm = (r["year"], r["month"] - 1) if r["month"] > 1 else (r["year"] - 1, 12)
        cube, names = read_raster(chain["data"] / "cube" / f"cube_{py}_{pm:02d}.tif", grid)
        row, col = grid.rowcol_from_id(np.array([r["cell_id"]]))
        assert r["vpd"] == pytest.approx(float(cube[names.index("vpd")][row[0], col[0]]), rel=1e-5)


def test_no_test_year_is_seen_in_training(chain):
    res = json.loads((chain["outputs"] / "metrics" / "forward.json").read_text(encoding="utf-8"))
    assert [f["test_year"] for f in res["folds"]] == [2019, 2020, 2021]
    assert all(f["train_years"][-1] < f["test_year"] for f in res["folds"])


def test_models_find_the_planted_rule_and_beat_what_cannot_see_it(chain):
    s = pd.read_csv(chain["outputs"] / "tables" / "forward.csv")
    full = s[(s["metric"] == "roc_auc") & (s["variant"] == "full")].set_index("scorer")
    for m in ("rf", "xgb"):
        assert full.loc[m, "mean"] > 0.7, full.loc[m]
        # the month-only reference knows nothing of the previous month's vpd
        assert full.loc[m, "vs_month_only"] > 0, full.loc[m]
