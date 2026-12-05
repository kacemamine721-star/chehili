"""End-to-end protocol on the synthetic fixture (tiny tuning grids so it runs in seconds)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tests.fixtures import synthetic as syn
from tn_wildfire.features import extract as fx
from tn_wildfire.features import sampling as fs
from tn_wildfire.geo.grid import read_raster
from tn_wildfire.maps import predict as mp
from tn_wildfire.models import experiment, train
from tn_wildfire.settings import load_config
from tn_wildfire.viz import tables

YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]
SEASON = [5, 6, 7, 8, 9, 10]


def test_protocol_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train,
        "PARAM_GRIDS",
        {
            "rf": {"clf__min_samples_leaf": [1, 5]},
            "xgb": {"clf__max_depth": [2, 3]},
            "mlp": {"clf__alpha": [1e-3, 1e-2]},
        },
    )
    monkeypatch.setattr(experiment, "PARAM_GRIDS", train.PARAM_GRIDS)
    grid = syn.small_grid()
    syn.write_cube(grid, tmp_path, YEARS, [4, 5, 6, 7, 8, 9])
    events, hot = syn.planted_events(grid, tmp_path, YEARS, SEASON, per_month=8)
    static, names = read_raster(tmp_path / "static_250m.tif", grid)
    mask = fs.forest_cells(static, names, 0.5)
    fires = fs.fire_samples(events, mask, grid, SEASON)
    neg = fs.nonfire_samples(fires, mask, np.empty((0, 2)), grid, SEASON, 2, 0.0, seed=42)
    df = fx.extract(pd.concat([fires, neg], ignore_index=True), grid, static, names, tmp_path)
    cand = fx.predictor_columns(names, syn.MONTHLY_BANDS, [])
    cfg = load_config("model")
    cfg = {**cfg, "evaluation": {**cfg["evaluation"], "bootstrap": 20, "permutation_repeats": 2}}
    static_df = df.copy()  # stand-in for the climatology variant
    res = experiment.run(df, cand, cfg, static_df=static_df)
    models, preds = res.pop("_models"), res.pop("_preds_test")
    json.dumps(res, default=str)  # serialisable
    assert res["models"]["rf"]["tuned"]["test_t050"]["roc_auc"] > 0.7
    assert res["reference"]["random"]["roc_auc"] < 0.65
    top = res["models"]["rf"]["permutation_importance"][0]["feature"]
    assert top == "vpd", top
    assert "external_2026" in res and len(res["spatial_block"]["rf"]["per_gov"]) >= 3
    assert set(preds.columns) >= {"p_rf", "p_xgb", "p_mlp", "label"}
    for fn in [
        tables.samples,
        tables.model_comparison,
        tables.tuned_params,
        tables.importance,
        tables.static_vs_monthly,
        tables.spatial_block,
        tables.external,
    ]:
        assert len(fn(res)) > 0

    # maps: one month, classes and disagreement
    frame = mp.feature_frame(grid, mask, static, names, {}, tmp_path, 2025, 8)
    g = mp.to_grid(
        grid, frame["cell_id"].to_numpy(), models["rf"].predict_proba(frame[res["features"]])[:, 1]
    )
    breaks = mp.class_breaks(g[mask], 5)
    cls = mp.classify(g, breaks)
    assert set(np.unique(cls[mask])) == {1, 2, 3, 4, 5} and (cls[~mask] == 0).all()
    v = mp.burned_validation(g, np.where(mask, (g > breaks[-1]).astype(float), np.nan), cls, 5)
    assert v["auc"] == 1.0

    # figures (smoke test: they must render from the generated structures)
    import geopandas as gpd
    from shapely.geometry import box

    from tn_wildfire.viz import figures as fg

    x0, y0, x1, y1 = grid.bounds
    govs = gpd.GeoDataFrame(
        {"gov_name": ["A", "B"]},
        geometry=[box(x0, y0, (x0 + x1) / 2, y1), box((x0 + x1) / 2, y0, x1, y1)],
        crs=grid.crs,
    )
    f = fires.assign(x=0.0, y=0.0)
    f["x"], f["y"] = grid.center_xy(*grid.rowcol_from_id(f["cell_id"].to_numpy()))
    figs = tmp_path / "figs"
    fg.fig1_study_area(grid, govs, mask, f, figs / "f1.png", cfg["split"])
    fg.fig2_correlation(
        pd.DataFrame(res["corr_train"]), [d["dropped"] for d in res["screening_drops"]], figs / "f2.png"
    )
    fg.fig3_confusion(res, figs / "f3.png")
    fg.fig4_roc(preds, res, figs / "f4.png")
    fg.fig5_importance(res, figs / "f5.png")
    season = np.stack([g, g, g, np.zeros_like(g)])
    fg.fig6_maps(
        grid, season, ["susc_rf", "susc_xgb", "susc_mlp", "disagreement_sd"], govs, "t", figs / "f6.png"
    )
    fg.class_map(grid, cls, govs, np.where(mask, 0.0, np.nan), "t", figs / "f7.png")
    assert len(list(figs.glob("*.png"))) == 7
