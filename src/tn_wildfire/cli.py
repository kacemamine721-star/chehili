"""Command line: `tn-wildfire <command>`. Each command reads configs/*.yaml and writes under data/ or outputs/."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import typer

from tn_wildfire.settings import get_settings, load_config, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True)
log = logging.getLogger("tn_wildfire")


def _grid():
    from tn_wildfire.geo.grid import Grid

    return Grid.from_config(load_config("region"))


def _data(*parts: str) -> Path:
    return get_settings().data_dir.joinpath(*parts)


@app.callback()
def main(verbose: bool = False) -> None:
    setup_logging(logging.DEBUG if verbose else logging.INFO)


# --------------------------------------------------------------------------------------------------------
# Earth Engine layers
# --------------------------------------------------------------------------------------------------------
@app.command()
def static() -> None:
    """Download static predictors to data/cube/static_250m.tif."""
    from tn_wildfire.data import gee

    gee.init()
    gee.download(
        gee.static_image(_grid()),
        _grid(),
        gee.STATIC_BANDS,
        _data("cube", "static_250m.tif"),
        chunk=3,
        tile=96,
        workers=8,
    )


@app.command()
def cube(
    start: str = typer.Option("2020-04", help="first predictor month YYYY-MM"),
    end: str = typer.Option("2026-09", help="last predictor month YYYY-MM"),
    months: str = typer.Option("4,5,6,7,8,9", help="calendar months to export (predictors for May-Oct)"),
    workers: int = 4,
    overwrite: bool = False,
) -> None:
    """Download monthly predictor stacks data/cube/cube_YYYY_MM.tif (incomplete months are refused)."""
    from tn_wildfire.data import gee

    gee.init()
    grid = _grid()
    keep = {int(m) for m in months.split(",")}
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    todo = [
        (y, m)
        for y in range(y0, y1 + 1)
        for m in range(1, 13)
        if (y, m) >= (y0, m0) and (y, m) <= (y1, m1) and m in keep
    ]

    def job(ym):
        y, m = ym
        out = _data("cube", f"cube_{y}_{m:02d}.tif")
        if out.exists() and not overwrite:
            return f"{y}-{m:02d} exists"
        gee.assert_month_complete(y, m)
        gee.download(gee.monthly_image(y, m), grid, gee.MONTHLY_BANDS, out)
        return f"{y}-{m:02d} done"

    failures = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, ym): ym for ym in todo}
        for f in as_completed(futs):
            try:
                log.info(f.result())
            except Exception as exc:  # report and continue; the month stays missing (never filled)
                failures.append((futs[f], str(exc)[:200]))
                log.error("%s failed: %s", futs[f], exc)
    if failures:
        log.error("%d months failed: %s", len(failures), failures)
        raise typer.Exit(1)


@app.command()
def burned(years: str = "2020,2021,2022,2023,2024,2025,2026", product: str = "modis") -> None:
    """Monthly burned flags (May-Oct) from MCD64A1 (modis) or VNP64A1 (viirs) -> data/cube/burned[_viirs]_YYYY.tif."""
    from tn_wildfire.data import gee

    gee.init()
    grid = _grid()
    for y in map(int, years.split(",")):
        ms = gee.burned_months_available(y, [5, 6, 7, 8, 9, 10], product)
        if not ms:
            log.warning("no %s burned-area months for %s", product, y)
            continue
        gee.download(
            gee.burned_image(y, ms, product), grid, [f"ba_{m:02d}" for m in ms], _burned_path(y, product)
        )


def _burned_path(year: int, product: str = "modis"):
    return _data("cube", f"burned_{year}.tif" if product == "modis" else f"burned_{product}_{year}.tif")


# --------------------------------------------------------------------------------------------------------
# FIRMS
# --------------------------------------------------------------------------------------------------------
@app.command()
def firms(workers: int = 2, overwrite: bool = False) -> None:
    """Download FIRMS VIIRS hotspots (SP archive, then NRT for the not-yet-reprocessed period)."""
    import pandas as pd

    from tn_wildfire.data import firms as fm

    cfg = load_config("datasets")["firms"]
    bbox = _grid().lonlat_bbox(cfg["bbox_margin_deg"])
    avail = fm.data_availability()
    _data("raw", "firms").mkdir(parents=True, exist_ok=True)
    avail.to_csv(_data("raw", "firms", "data_availability.csv"), index=False)
    av = {
        r.data_id: (pd.Timestamp(r.min_date).date(), pd.Timestamp(r.max_date).date())
        for r in avail.itertuples()
    }
    first, last = date(min(cfg["years"]), 1, 1), date(max(cfg["years"]), 12, 31)
    sp_end: dict[str, date] = {}
    for src in cfg["sources_sp"]:
        if src not in av:
            log.warning("%s not in FIRMS availability table", src)
            continue
        s, e = max(first, av[src][0]), min(last, av[src][1])
        sp_end[src.split("_")[1]] = e
        out = _data("raw", "firms", f"{src}.csv")
        if out.exists() and not overwrite:
            log.info("%s exists, skipped (use --overwrite)", out.name)
            continue
        fm.download_source(src, s, e, bbox, out, workers)
    for src in cfg["sources_nrt"]:
        if src not in av:
            log.warning("%s not in FIRMS availability table", src)
            continue
        sat = src.split("_")[1]
        s = max(first, av[src][0])
        # NRT only after the SP archive ends (for satellites without SP, e.g. NOAA-21: after the latest SP end)
        s = max(s, sp_end.get(sat, max(sp_end.values())) + timedelta(days=1))
        e = min(last, av[src][1])
        out = _data("raw", "firms", f"{src}.csv")
        if out.exists() and not overwrite:
            log.info("%s exists, skipped (use --overwrite)", out.name)
            continue
        if s <= e:
            fm.download_source(src, s, e, bbox, out, workers)


@app.command()
def events() -> None:
    """Filter hotspots and group them into fire events -> data/interim/{hotspots,events}.parquet."""
    import numpy as np

    from tn_wildfire.data import firms as fm

    grid = _grid()
    lab = load_config("datasets")["labels"]
    hot = fm.load_hotspots(sorted(_data("raw", "firms").glob("VIIRS_*.csv")))
    hot = fm.filter_hotspots(hot)
    hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
    r, c = grid.rowcol(hot["x"].to_numpy(), hot["y"].to_numpy())
    hot["cell_id"] = grid.cell_id(r, c)
    hot = hot[hot["cell_id"] >= 0].reset_index(drop=True)
    labels = fm.group_events(
        hot["x"].to_numpy(),
        hot["y"].to_numpy(),
        hot["acq_datetime"],
        lab["group_distance_m"],
        lab["group_days"],
    )
    ev = fm.summarise_events(hot, labels)
    r, c = grid.rowcol(ev["x"].to_numpy(), ev["y"].to_numpy())
    ev["cell_id"] = grid.cell_id(r, c)
    out = _data("interim")
    out.mkdir(parents=True, exist_ok=True)
    hot.assign(event=labels).to_parquet(out / "hotspots.parquet")
    ev.to_parquet(out / "events.parquet")
    log.info(
        "hotspots %d -> events %d (season events %d)",
        len(hot),
        len(ev),
        int(np.isin(ev["month"], lab["season_months"]).sum()),
    )


# --------------------------------------------------------------------------------------------------------
# local layers
# --------------------------------------------------------------------------------------------------------
def _static():
    from tn_wildfire.geo.grid import read_raster

    return read_raster(_data("cube", "static_250m.tif"), _grid())


def _extra() -> dict:
    from tn_wildfire.geo.grid import read_raster

    arr, names = read_raster(_data("cube", "distances_250m.tif"), _grid())
    return {n: arr[i] for i, n in enumerate(names)}


@app.command()
def distances() -> None:
    """Distance to OSM roads, cropland and built-up (m) -> data/cube/distances_250m.tif."""
    import numpy as np

    from tn_wildfire.data import osm
    from tn_wildfire.geo.grid import write_raster

    grid = _grid()
    cfg = load_config("datasets")["osm"]
    z = osm.download_geofabrik(cfg["url"], _data("raw", "osm", "tunisia-latest-free.shp.zip"))
    road = osm.road_distance(z, cfg["road_layer"], grid, cfg["raster_cell"])
    st, names = _static()
    crop = osm.class_distance(st[names.index("frac_crop")], grid.cell)
    built = osm.class_distance(st[names.index("frac_built")], grid.cell)
    write_raster(
        _data("cube", "distances_250m.tif"),
        grid,
        np.stack([road, crop, built]),
        band_names=["dist_road_m", "dist_crop_m", "dist_built_m"],
    )


@app.command()
def climatology(years: str = "2020,2021,2022,2023", months: str = "4,5,6,7,8,9") -> None:
    """All-years average of the monthly predictors (training years only) -> data/cube/clim_2020_2023.tif.

    Used for question 4 (static model on multi-year averages, as in Choi et al.).
    """
    import numpy as np

    from tn_wildfire.features.extract import cube_path
    from tn_wildfire.geo.grid import read_raster, write_raster

    grid = _grid()
    ys, ms = [int(v) for v in years.split(",")], [int(v) for v in months.split(",")]
    stack, names = [], None
    for y in ys:
        for m in ms:
            a, names = read_raster(cube_path(_data("cube"), y, m), grid)
            stack.append(a)
    mean = np.nanmean(np.stack(stack), axis=0).astype("float32")
    write_raster(_data("cube", f"clim_{ys[0]}_{ys[-1]}.tif"), grid, mean, band_names=names)


def _build_samples(ratio: int, buffer_m: float):
    """Fire samples + non-fire samples (given ratio and buffer) with their predictors extracted."""
    import pandas as pd

    from tn_wildfire.features import extract as fx
    from tn_wildfire.features import sampling as fs

    grid = _grid()
    region, lab, mcfg = load_config("region"), load_config("datasets")["labels"], load_config("model")
    st, names = _static()
    mask = fs.forest_cells(st, names, region["forest"]["min_fraction"])
    ev = pd.read_parquet(_data("interim", "events.parquet"))
    hot = pd.read_parquet(_data("interim", "hotspots.parquet"))
    fires = fs.fire_samples(ev, mask, grid, lab["season_months"])
    neg = fs.nonfire_samples(
        fires, mask, hot[["x", "y"]].to_numpy(), grid, lab["season_months"], ratio, buffer_m, mcfg["seed"]
    )
    s = pd.concat([fires, neg], ignore_index=True)
    df = fx.extract(s, grid, st, names, _data("cube"), _extra())
    return fires, neg, s, df, mask


@app.command()
def samples() -> None:
    """Build fire / non-fire samples with predictors -> data/interim/samples.parquet (+ samples_static)."""
    import numpy as np

    from tn_wildfire.geo.grid import read_raster

    grid = _grid()
    mcfg = load_config("model")
    fires, neg, s, df, mask = _build_samples(mcfg["sampling"]["ratio"], mcfg["sampling"]["buffer_m"])
    out = _data("interim")
    df.to_parquet(out / "samples.parquet")
    # all-years-average variant for question 4
    clim, cn = read_raster(_data("cube", "clim_2020_2023.tif"), grid)
    r, c = grid.rowcol_from_id(s["cell_id"].to_numpy())
    sdf = df.drop(columns=cn).copy()
    for i, n in enumerate(cn):
        sdf[n] = clim[i, r, c]
    sdf.to_parquet(out / "samples_static.parquet")
    log.info(
        "samples: %d fires, %d non-fires; forest cells %d; per year %s",
        len(fires),
        len(neg),
        int(mask.sum()),
        s.groupby(["year", "label"]).size().unstack().to_dict(),
    )
    np.save(out / "forest_mask.npy", mask)


@app.command()
def train(version: str = typer.Option("p6-v1", help="model version / output name")) -> None:
    """Run the Project 6 protocol; write outputs/metrics/<version>.json, tables and data/registry/<version>/."""
    import json

    import joblib
    import pandas as pd

    from tn_wildfire import __version__
    from tn_wildfire.data.gee import MONTHLY_BANDS
    from tn_wildfire.features.extract import predictor_columns
    from tn_wildfire.models import experiment

    cfg = load_config("model")
    df = pd.read_parquet(_data("interim", "samples.parquet"))
    sdf = pd.read_parquet(_data("interim", "samples_static.parquet"))
    _, names = _static()
    cand = predictor_columns(names, MONTHLY_BANDS, list(_extra().keys()))
    res = experiment.run(df, cand, cfg, static_df=sdf)
    models, preds = res.pop("_models"), res.pop("_preds_test")
    res["version"], res["package_version"] = version, __version__
    rep = get_settings().outputs_dir
    (rep / "metrics").mkdir(parents=True, exist_ok=True)
    (rep / "tables").mkdir(parents=True, exist_ok=True)
    (rep / "metrics" / f"{version}.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    preds.to_csv(rep / "tables" / f"{version}_test_predictions.csv", index=False)
    reg = _data("registry", version)
    reg.mkdir(parents=True, exist_ok=True)
    for n, m in models.items():
        joblib.dump(m, reg / f"{n}.joblib")
    meta = {
        "version": version,
        "features": res["features"],
        "train_years": cfg["split"]["train_years"],
        "grid": load_config("region")["grid"],
        "tuned_params": {n: res["models"][n]["tuned_params"] for n in models},
    }
    (reg / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("features used: %s", res["features"])


@app.command()
def benchmark(version: str = "p6-v1") -> None:
    """Extra model families on the same samples/features/split -> outputs/metrics/<version>_benchmark.json."""
    import json

    import pandas as pd

    from tn_wildfire.models import benchmark as bm

    rep = get_settings().outputs_dir
    main = json.loads((rep / "metrics" / f"{version}.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(_data("interim", "samples.parquet"))
    res = bm.run(df, main["features"], load_config("model"))
    (rep / "metrics" / f"{version}_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    tab = bm.table(res, main)
    tab.to_csv(rep / "tables" / f"{version}_benchmark.csv", index=False)
    log.info("benchmark:\n%s", tab.to_string(index=False))


@app.command()
def sensitivity(version: str = "p6-v1") -> None:
    """Buffer distance, fire:non-fire ratio and LST in/out (baseline models) -> <version>_sensitivity.json."""
    import json

    import pandas as pd

    from tn_wildfire.models import sensitivity as sv

    cfg, rep = load_config("model"), get_settings().outputs_dir
    feats = json.loads((rep / "metrics" / f"{version}.json").read_text(encoding="utf-8"))["features"]
    sc = cfg["sampling"]
    res: dict = {"features": feats, "buffer_m": {}, "ratio": {}, "lst": {}}
    for b in sc["sensitivity_buffers_m"]:
        df = _build_samples(sc["ratio"], b)[3]
        res["buffer_m"][str(b)] = sv.score(df, feats, cfg)
        log.info(
            "buffer %s m: %s", b, {k: round(v["roc_auc"], 3) for k, v in res["buffer_m"][str(b)].items()}
        )
    for r in sc["sensitivity_ratios"]:
        df = _build_samples(r, sc["buffer_m"])[3]
        res["ratio"][f"1:{r}"] = sv.score(df, feats, cfg)
        log.info("ratio 1:%s: %s", r, {k: round(v["roc_auc"], 3) for k, v in res["ratio"][f"1:{r}"].items()})
    df = pd.read_parquet(_data("interim", "samples.parquet"))
    res["lst"]["without LST (screened set)"] = sv.score(df, feats, cfg)
    res["lst"]["with LST (lst_day forced in)"] = sv.score(df, [*feats, "lst_day"], cfg)
    res["lst"]["LST instead of t2m"] = sv.score(df, [f if f != "t2m" else "lst_day" for f in feats], cfg)
    (rep / "metrics" / f"{version}_sensitivity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for factor in ["buffer_m", "ratio", "lst"]:
        sv.table(res, factor).to_csv(rep / "tables" / f"{version}_sensitivity_{factor}.csv", index=False)


@app.command()
def export(version: str = "p6-v1") -> None:
    """Hand-in bundle: sample tables as CSV, season GeoTIFFs, package versions -> outputs/deliverables/."""
    import shutil
    import subprocess
    import sys

    import pandas as pd

    out = get_settings().outputs_dir / "deliverables"
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "maps_geotiff").mkdir(parents=True, exist_ok=True)
    for name in ["samples", "samples_static"]:
        pd.read_parquet(_data("interim", f"{name}.parquet")).to_csv(
            out / "samples" / f"{name}.csv", index=False
        )
    for f in ["events", "hotspots"]:
        pd.read_parquet(_data("interim", f"{f}.parquet")).to_csv(
            out / "samples" / f"firms_{f}.csv", index=False
        )
    for f in sorted(_data("maps", version).glob("*_20[0-9][0-9].tif")):  # season and class rasters
        shutil.copy2(f, out / "maps_geotiff" / f.name)
    freeze = subprocess.run(
        ["uv", "pip", "freeze", "--python", sys.executable], check=True, capture_output=True, text=True
    )
    (out / "requirements-frozen.txt").write_text(
        f"# python {sys.version.split()[0]}\n{freeze.stdout}", encoding="utf-8"
    )
    log.info("deliverables in %s", out)


@app.command()
def maps(version: str = "p6-v1", years: str = "2020,2021,2022,2023,2024,2025,2026") -> None:
    """Monthly susceptibility for May-Oct of each year, season means, classes, disagreement, burned-area check."""
    import json

    import joblib
    import numpy as np

    from tn_wildfire.geo.grid import read_raster, write_raster
    from tn_wildfire.maps import predict as mp

    grid = _grid()
    reg = _data("registry", version)
    meta = json.loads((reg / "metadata.json").read_text(encoding="utf-8"))
    feats = meta["features"]
    models = {n: joblib.load(reg / f"{n}.joblib") for n in ["rf", "xgb", "mlp"]}
    st, names = _static()
    mask = np.load(_data("interim", "forest_mask.npy"))
    extra = _extra()
    ys = [int(v) for v in years.split(",")]
    season = load_config("datasets")["labels"]["season_months"]
    out = _data("maps", version)
    seasons: dict[int, dict[str, np.ndarray]] = {}
    for y in ys:
        acc = {n: [] for n in models}
        for m in season:
            try:
                df = mp.feature_frame(grid, mask, st, names, extra, _data("cube"), y, m)
            except FileNotFoundError as exc:
                log.warning("skip %s-%02d: %s", y, m, exc)
                continue
            for n, model in models.items():
                g = mp.to_grid(grid, df["cell_id"].to_numpy(), model.predict_proba(df[feats])[:, 1])
                acc[n].append(g)
                write_raster(out / f"risk_{n}_{y}_{m:02d}.tif", grid, g, band_names=[f"susceptibility_{n}"])
        if all(acc.values()):
            seasons[y] = {n: np.nanmean(np.stack(v), axis=0) for n, v in acc.items()}
    ncls = load_config("model")["evaluation"]["risk_classes"]
    train_years = load_config("model")["split"]["train_years"]
    report = {"note": "relative susceptibility (1:2 sampling), not probability", "seasons": {}, "breaks": {}}
    for n in models:
        ref = np.nanmean(np.stack([seasons[y][n] for y in train_years if y in seasons]), axis=0)
        report["breaks"][n] = mp.class_breaks(ref[mask], ncls)
    for y, d in seasons.items():
        stack = np.stack([d[n] for n in models])
        disagreement = np.nanstd(stack, axis=0)
        write_raster(
            out / f"season_{y}.tif",
            grid,
            np.concatenate([stack, disagreement[None]]),
            band_names=[f"susc_{n}" for n in models] + ["disagreement_sd"],
        )
        classes = np.stack([mp.classify(d[n], report["breaks"][n]) for n in models])
        write_raster(
            out / f"class_{y}.tif", grid, classes, band_names=[f"class_{n}" for n in models], nodata=0
        )
        gid = st[names.index("gov_id")]
        report["seasons"][y] = {
            "gov_classes": {
                n: {
                    str(int(g)): np.bincount(classes[i][mask & (gid == g)].astype(int), minlength=ncls + 1)[
                        1:
                    ].tolist()
                    for g in np.unique(gid[mask])
                    if g > 0
                }
                for i, n in enumerate(models)
            }
        }
        for product in ["modis", "viirs"]:
            bpath = _burned_path(y, product)
            if not bpath.exists():
                continue
            b, _ = read_raster(bpath, grid)
            burned = np.where(mask, np.nanmax(b, axis=0), np.nan)
            report["seasons"][y][product] = {
                n: mp.burned_validation(np.where(mask, d[n], np.nan), burned, classes[i], ncls)
                for i, n in enumerate(models)
            }
    rep = get_settings().outputs_dir / "metrics" / f"{version}_maps.json"
    rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    meta["class_breaks"] = report["breaks"]
    (reg / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@app.command()
def boundaries() -> None:
    """Governorate polygons (geoBoundaries ADM1 via Earth Engine) -> data/raw/governorates.geojson."""
    import json

    from tn_wildfire.data import gee

    gee.init(get_settings().require("ee_project"))
    fc = gee.governorates().map(lambda f: f.simplify(50))
    out = _data("raw", "governorates.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fc.getInfo()), encoding="utf-8")
    log.info("wrote %s", out)


@app.command()
def figures(version: str = "p6-v1", map_year: int = 2025) -> None:
    """Figs 1-6 of the report from the generated metrics, predictions and maps -> outputs/figures/."""
    import json

    import numpy as np
    import pandas as pd

    from tn_wildfire.geo.grid import read_raster
    from tn_wildfire.geo.regions import load_governorates
    from tn_wildfire.viz import figures as fg

    grid, rep = _grid(), get_settings().outputs_dir
    figs = rep / "figures"
    govs = load_governorates(_data("raw", "governorates.geojson"))
    metrics = json.loads((rep / "metrics" / f"{version}.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(rep / "tables" / f"{version}_test_predictions.csv")
    mask = np.load(_data("interim", "forest_mask.npy"))
    s = pd.read_parquet(_data("interim", "samples.parquet"))
    fires = s[s["label"] == 1].copy()
    fires["x"], fires["y"] = grid.center_xy(*grid.rowcol_from_id(fires["cell_id"].to_numpy()))
    fg.fig1_study_area(grid, govs, mask, fires, figs / "fig1_study_area.png", load_config("model")["split"])
    corr = pd.DataFrame(metrics["corr_train"])
    dropped = [d["dropped"] for d in metrics["screening_drops"]]
    fg.fig2_correlation(corr, dropped, figs / "fig2_correlation.png")
    fg.fig3_confusion(metrics, figs / "fig3_confusion.png")
    fg.fig4_roc(preds, metrics, figs / "fig4_roc.png")
    fg.fig5_importance(metrics, figs / "fig5_importance.png")
    fg.fig_pr(preds, metrics, figs / "fig_pr_curves.png")
    sens_path = rep / "metrics" / f"{version}_sensitivity.json"
    if sens_path.exists():
        fg.fig_sensitivity(json.loads(sens_path.read_text(encoding="utf-8")), figs / "fig_sensitivity.png")
    season, names = read_raster(_data("maps", version, f"season_{map_year}.tif"), grid)
    fg.fig6_maps(
        grid,
        season,
        names,
        govs,
        f"Fire season (May-Oct) {map_year}: mean monthly susceptibility",
        figs / f"fig6_maps_{map_year}.png",
    )
    cls, _ = read_raster(_data("maps", version, f"class_{map_year}.tif"), grid)
    bpath = _data("cube", f"burned_{map_year}.tif")
    aoi = read_raster(_data("cube", "static_250m.tif"), grid)
    aoi = aoi[0][aoi[1].index("aoi")] > 0.5
    burned = np.where(aoi, np.nanmax(read_raster(bpath, grid)[0], axis=0), np.nan) if bpath.exists() else None
    fg.class_map(
        grid,
        np.nan_to_num(cls[0]).astype(int),
        govs,
        burned,
        f"Random forest risk classes, season {map_year}",
        figs / f"fig_classes_rf_{map_year}.png",
    )
    log.info("figures written to %s", figs)


if __name__ == "__main__":
    app()
