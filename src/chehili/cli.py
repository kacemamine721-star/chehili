"""Command line: `chehili <command>`. Each command reads configs/*.yaml and writes under data/ or outputs/."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import typer

from chehili.settings import get_settings, load_config, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True)
log = logging.getLogger("chehili")


def _grid():
    from chehili.geo.grid import Grid

    return Grid.from_config(_region())


def _region() -> dict:
    """Study area and grid (configs/region.yaml)."""
    return load_config("region")


def _mcfg() -> dict:
    """Labels, years, sampling and models (configs/model.yaml)."""
    return load_config("model")


def _data(*parts: str) -> Path:
    return get_settings().data_dir.joinpath(*parts)


def _interim(*parts: str) -> Path:
    """data/interim/...: fires, samples and masks."""
    return _data("interim", *parts)


@app.callback()
def main(verbose: bool = False) -> None:
    setup_logging(logging.DEBUG if verbose else logging.INFO)


# --------------------------------------------------------------------------------------------------------
# Earth Engine layers
# --------------------------------------------------------------------------------------------------------
@app.command()
def static() -> None:
    """Download static predictors to data/cube/static_250m.tif."""
    from chehili.data import gee

    gee.init()
    gee.download(
        gee.static_image(_grid(), _region()),
        _grid(),
        gee.STATIC_BANDS,
        _data("cube", "static_250m.tif"),
        chunk=3,
        tile=96,
        workers=8,
    )


@app.command()
def cube(
    start: str = typer.Option("2012-04", help="first predictor month YYYY-MM"),
    end: str = typer.Option("2026-09", help="last predictor month YYYY-MM"),
    months: str = typer.Option("4,5,6,7,8,9", help="calendar months to export (predictors for May-Oct)"),
    workers: int = 4,
    overwrite: bool = False,
) -> None:
    """Download monthly predictor stacks data/cube/cube_YYYY_MM.tif (incomplete months are refused)."""
    from chehili.data import gee

    gee.init()
    grid = _grid()
    veg = _region().get("vegetation_past_only")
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
        gee.download(gee.monthly_image(y, m, veg), grid, gee.MONTHLY_BANDS, out)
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
def burned(years: str = ",".join(map(str, range(2012, 2027))), product: str = "modis") -> None:
    """Monthly burned flags (May-Oct) from MCD64A1 (modis) or VNP64A1 (viirs) -> data/cube/burned[_viirs]_YYYY.tif."""
    from chehili.data import gee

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

    from chehili.data import firms as fm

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


@app.command("firms-archive")
def firms_archive() -> None:
    """FIRMS yearly country archive (VIIRS S-NPP SP, no MAP_KEY) clipped to the grid -> data/raw/firms/archive/."""
    from chehili.data import firms as fm

    cfg = load_config("datasets")
    a = cfg["firms_archive"]
    bbox = _grid().lonlat_bbox(cfg["firms"]["bbox_margin_deg"])
    fm.download_country_archive(
        a["base"], a["sensor"], a["source"], a["years"], a["countries"], bbox, _data("raw", "firms", a["out"])
    )


@app.command("effis-burned")
def effis_burned(download: bool = True) -> None:
    """EFFIS burnt-area polygons (public WFS) -> data/raw/effis/, checked against S-NPP, MCD64A1 and VNP64A1.

    Writes data/interim/effis_burnt_areas.parquet, outputs/metrics/effis_check.json,
    outputs/tables/effis_check_{by_size,by_year,by_source,recall}.csv and outputs/figures/effis_check.png.
    Needs `events`, `burned` rasters and `boundaries`.
    """
    import json

    import pandas as pd
    from shapely.geometry import box

    from chehili.data import effis as ef
    from chehili.geo.regions import load_governorates
    from chehili.viz import figures as fg

    cfg = load_config("datasets")["effis"]
    ck = cfg["check"]
    grid, rep = _grid(), get_settings().outputs_dir
    raw = _data("raw", cfg["out"])
    if download or not raw.exists():
        ef.download_burnt_areas(cfg["wfs"], cfg["layer"], grid.lonlat_bbox(cfg["bbox_margin_deg"]), raw)
    parts = [ef.load_burnt_areas(raw, grid.crs, source="wfs")]
    for req in cfg.get("requests", []):
        p = _data("raw", req["path"])
        if not p.exists():
            raise FileNotFoundError(f"EFFIS delivery listed in configs/datasets.yaml is missing: {p}")
        parts.append(ef.load_burnt_areas(p, grid.crs, source=req["label"]))
    ba = pd.concat(parts, ignore_index=True)
    n_all = {str(k): int(v) for k, v in ba["source"].value_counts().items()}
    ba = ba[ba.geometry.centroid.within(box(*grid.bounds))].reset_index(drop=True)
    n_dup = int(ba.duplicated(["source", "effis_id"]).sum())
    hot = pd.read_parquet(_interim("hotspots.parquet"))
    ev = pd.read_parquet(_interim("events.parquet"))

    ba = ba.join(ef.match_hotspots(ba, hot, ck["hotspot_buffer_m"], ck["date_tolerance_days"]))
    # only polygons inside the S-NPP record can be checked against it (fire date - tolerance >= first detection)
    first_hot = pd.to_datetime(hot["acq_datetime"]).dt.tz_localize(None).min().normalize()
    ba["checkable"] = ba["fire_date"] - pd.Timedelta(days=ck["date_tolerance_days"]) >= first_hot
    ba["matched"] = (ba["n_hotspots"] > 0).where(ba["checkable"])
    for prod in ("modis", "viirs"):
        o = ef.burned_overlap(ba, grid, lambda y, p=prod: _burned_path(y, p), ck["burned_months"])
        ba[f"{prod}_burned_share"] = o["burned_share"]
        ba["burned_cells"] = o["burned_cells"]
    ba["size_class"] = ef.size_class(ba["area_ha"], ck["size_edges_ha"])

    def summary(g):
        c = g[g["checkable"]]
        return pd.Series({
            "n": len(g),
            "n_checkable": len(c),
            "area_ha": float(g["area_ha"].sum()),
            "match_rate": float(c["matched"].astype(bool).mean()) if len(c) else float("nan"),
            "median_offset_days": float(c["offset_days"].median()) if c["matched"].astype(bool).any()
            else float("nan"),
            "modis_any_rate": float((g["modis_burned_share"] > 0).sum() / g["modis_burned_share"].notna().sum())
            if g["modis_burned_share"].notna().any() else float("nan"),
            "viirs_any_rate": float((g["viirs_burned_share"] > 0).sum() / g["viirs_burned_share"].notna().sum())
            if g["viirs_burned_share"].notna().any() else float("nan"),
            "n_with_burned_product": int(g["modis_burned_share"].notna().sum()),
        })

    order = {s: i for i, s in enumerate(ef.size_class(pd.Series([*ck["size_edges_ha"]]), ck["size_edges_ha"]))}
    by_size = ba.groupby("size_class").apply(summary, include_groups=False).reset_index()
    by_size = by_size.sort_values("size_class", key=lambda s: s.map(order)).reset_index(drop=True)
    by_year = ba.groupby(["country", "year"]).apply(summary, include_groups=False).reset_index()
    by_source = ba.groupby(["source", "map_source"]).apply(summary, include_groups=False).reset_index()

    # reverse direction: are VIIRS events of the same years inside an EFFIS polygon?
    years = sorted(ba["year"].unique())
    evy = ev[ev["year"].isin(years)].copy()
    evy["in_effis"] = ef.event_recall(evy, ba, ck["event_match_m"], ck["date_tolerance_days"])
    evy["hotspot_class"] = pd.cut(evy["n_hotspots"], [0, 1, 4, 19, 10**9], labels=["1", "2-4", "5-19", ">=20"])
    recall = evy.groupby("hotspot_class", observed=True).agg(n_events=("in_effis", "size"),
                                                              share_in_effis=("in_effis", "mean")).reset_index()

    ge30 = ba[(ba["area_ha"] >= 30) & ba["checkable"]]
    rate30 = float(ge30["matched"].astype(bool).mean())
    off30 = float(ge30.loc[ge30["matched"].astype(bool), "offset_days"].median())
    credible = rate30 >= ck["min_match_rate_ge30"] and abs(off30) <= ck["max_abs_median_offset_days"]
    res = {
        "source": {"wfs": cfg["wfs"], "layer": cfg["layer"], "downloaded_features": n_all,
                   "in_grid": len(ba), "duplicate_ids": n_dup,
                   "years": [int(years[0]), int(years[-1])],
                   "by_country": ba["country"].value_counts().to_dict()},
        "area_consistency_median_ratio": float((ba["geom_area_ha"] / ba["area_ha"].where(ba["area_ha"] > 0)).median()),
        "rule": {k: ck[k] for k in ("min_match_rate_ge30", "max_abs_median_offset_days", "hotspot_buffer_m",
                                    "date_tolerance_days")},
        "ge30": {"n": len(ge30), "match_rate": rate30, "median_offset_days": off30},
        "credible_as_validation_perimeters": bool(credible),
        "by_size": by_size.to_dict(orient="records"),
        "by_source": by_source.to_dict(orient="records"),
        "viirs_event_recall": recall.astype({"hotspot_class": str}).to_dict(orient="records"),
    }
    (rep / "metrics").mkdir(parents=True, exist_ok=True)
    (rep / "metrics" / "effis_check.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    for name, df in (("by_size", by_size), ("by_year", by_year), ("by_source", by_source), ("recall", recall)):
        df.to_csv(rep / "tables" / f"effis_check_{name}.csv", index=False)
    _interim("effis_burnt_areas.parquet").parent.mkdir(parents=True, exist_ok=True)
    ba.to_parquet(_interim("effis_burnt_areas.parquet"))
    govs = load_governorates(_data("raw", "governorates.geojson"))
    fg.fig_effis_check(ba, govs, grid, by_size, rep / "figures" / "effis_check.png")
    log.info("EFFIS by size class:\n%s", by_size.round(3).to_string(index=False))
    log.info("VIIRS events inside an EFFIS polygon:\n%s", recall.round(3).to_string(index=False))
    log.info("polygons >= 30 ha: n=%d, S-NPP match %.2f, median offset %.1f d -> credible: %s",
             len(ge30), rate30, off30, credible)


def _firms_files(specs: list[dict]) -> list[tuple]:
    """(path, from, to) of every FIRMS file matching the config entries; a pattern without a file is an error."""
    files = []
    for spec in specs:
        found = sorted(_data("raw", "firms").glob(spec["glob"]))
        if not found:
            raise FileNotFoundError(f"no FIRMS file matches {spec['glob']} (run `firms` / `firms-archive`)")
        files += [(p, spec.get("from"), spec.get("to")) for p in found]
    return files


@app.command()
def events() -> None:
    """Filter hotspots and group them into fire events -> data/interim/{hotspots,events}.parquet.

    The FIRMS files (and date windows) come from the model config (`labels.firms_files`).
    """
    import numpy as np

    from chehili.data import firms as fm

    grid = _grid()
    lab = load_config("datasets")["labels"]
    files = _firms_files(_mcfg()["labels"]["firms_files"])
    log.info("FIRMS files: %s", [(p.name, a, b) for p, a, b in files])
    hot = fm.load_hotspots(files)
    years = _mcfg()["labels"]["years"]
    hot = hot[hot["acq_datetime"].dt.year.isin(years)]
    hot = fm.filter_hotspots(hot)
    hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
    hot = fm.drop_heat_sources(hot, _region().get("heat_sources", []), grid.to_xy)
    r, c = grid.rowcol(hot["x"].to_numpy(), hot["y"].to_numpy())
    hot["cell_id"] = grid.cell_id(r, c)
    hot = hot[hot["cell_id"] >= 0].reset_index(drop=True)
    hot["year"] = hot["acq_datetime"].dt.year
    labels = fm.group_events(
        hot["x"].to_numpy(),
        hot["y"].to_numpy(),
        hot["acq_datetime"],
        lab["group_distance_m"],
        lab["group_days"],
    )
    ev = fm.summarise_events(hot, labels, _region().get("strongest_first", False))
    r, c = grid.rowcol(ev["x"].to_numpy(), ev["y"].to_numpy())
    ev["cell_id"] = grid.cell_id(r, c)
    out = _interim()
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
    """Static layers. With `forest.landcover_year` in the region, every land-cover fraction comes from that year."""
    from chehili.geo.grid import read_raster

    st, names = read_raster(_data("cube", "static_250m.tif"), _grid())
    year = _region()["forest"].get("landcover_year")
    if year:
        lc, bands = read_raster(_data("cube", f"landcover_{year}_250m.tif"), _grid())
        for i, n in enumerate(bands):
            st[names.index(n)] = lc[i]
    return st, names


@app.command()
def landcover() -> None:
    """Land-cover fractions of the region's `forest.landcover_year` -> data/cube/landcover_YYYY_250m.tif."""
    from chehili.data import gee

    year = _region()["forest"].get("landcover_year")
    if not year:
        raise typer.BadParameter("this region uses WorldCover (no forest.landcover_year)")
    gee.init()
    out = _data("cube", f"landcover_{year}_250m.tif")
    gee.download(gee.landcover_image(_grid(), year), _grid(), gee.LANDCOVER_BANDS, out, chunk=3, tile=256, workers=6)


def _extra() -> dict:
    from chehili.geo.grid import read_raster

    arr, names = read_raster(_data("cube", "distances_250m.tif"), _grid())
    return {n: arr[i] for i, n in enumerate(names)}


@app.command()
def distances() -> None:
    """Distance to OSM roads, cropland and built-up (m) -> data/cube/distances_250m.tif."""
    import numpy as np

    from chehili.data import osm
    from chehili.geo.grid import write_raster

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


def _split_years(mcfg: dict) -> list[list[int]]:
    sp = mcfg["split"]
    return [sp["train_years"], sp["test_years"], sp["external_years"]]


def _fire_and_hotspots():
    """Forest mask, fire samples and hotspots (x, y, year)."""
    import pandas as pd

    from chehili.features import sampling as fs

    grid = _grid()
    region, lab = _region(), load_config("datasets")["labels"]
    st, names = _static()
    mask = fs.forest_cells(st, names, region["forest"]["min_fraction"])
    ev = pd.read_parquet(_interim("events.parquet"))
    hot = pd.read_parquet(_interim("hotspots.parquet"))
    if "year" not in hot:
        hot["year"] = pd.to_datetime(hot["acq_datetime"], utc=True).dt.year
    fires = fs.fire_samples(ev, mask, grid, lab["season_months"])
    return mask, fires, hot


def _nonfire(fires, mask, hot, ratio, buffer_m, seed, scope=None, month_matching=None, splits=None):
    from chehili.features import sampling as fs

    mcfg, lab = _mcfg(), load_config("datasets")["labels"]
    sc = mcfg["sampling"]
    return fs.nonfire_by_split(
        fires,
        mask,
        hot,
        _grid(),
        lab["season_months"],
        ratio,
        buffer_m,
        seed,
        splits or _split_years(mcfg),
        scope=scope or sc.get("buffer_scope", "all"),
        month_matching=sc.get("month_matching", False) if month_matching is None else month_matching,
    )


def _build_samples(ratio: int, buffer_m: float):
    """Fire samples + non-fire samples (given ratio and buffer) with their predictors extracted."""
    import pandas as pd

    from chehili.features import extract as fx

    mask, fires, hot = _fire_and_hotspots()
    neg = _nonfire(fires, mask, hot, ratio, buffer_m, _mcfg()["seed"])
    s = pd.concat([fires, neg], ignore_index=True)
    st, names = _static()
    df = fx.extract(s, _grid(), st, names, _data("cube"), _extra())
    return fires, neg, s, df, mask


@app.command()
def samples() -> None:
    """Build fire / non-fire samples with predictors -> data/interim/samples.parquet."""
    import numpy as np

    mcfg = _mcfg()
    fires, neg, s, df, mask = _build_samples(mcfg["sampling"]["ratio"], mcfg["sampling"]["buffer_m"])
    out = _interim()
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    log.info(
        "samples: %d fires, %d non-fires; forest cells %d; per year %s",
        len(fires),
        len(neg),
        int(mask.sum()),
        s.groupby(["year", "label"]).size().unstack().to_dict(),
    )
    np.save(out / "forest_mask.npy", mask)


def _panel(mask):
    from chehili.features.panel import ForestPanel

    st, names = _static()
    return ForestPanel(_grid(), mask, st, names, _data("cube"), _extra())


@app.command()
def forward(n_draws: int | None = None) -> None:
    """Forward-chaining validation (D-020): every year 2016-2025 predicted from the earlier years only.

    Writes outputs/metrics/forward.json, tables/forward{,_years}.csv and figures/forward.png.
    """
    import json

    import numpy as np
    import pandas as pd

    from chehili.data.gee import MONTHLY_BANDS
    from chehili.features.extract import predictor_columns
    from chehili.models import forward as fw
    from chehili.viz import figures as fg

    cfg, rep, grid = _mcfg(), get_settings().outputs_dir, _grid()
    f, sc = cfg["forward"], cfg["sampling"]
    season = load_config("datasets")["labels"]["season_months"]
    mask, fires, hot = _fire_and_hotspots()
    panel = _panel(mask)
    _, names = _static()
    cand = predictor_columns(names, MONTHLY_BANDS, list(_extra().keys()))

    def build_train(train_years, _test_year, draw):
        pos = fires[fires["year"].isin(train_years)]
        neg = _nonfire(pos, mask, hot, sc["ratio"], sc["buffer_m"], cfg["seed"] + draw, scope="split",
                       splits=[train_years])
        return with_history(panel.frame(pd.concat([pos, neg], ignore_index=True)))

    def build_population(year):
        frac = cfg["evaluation"]["population_nonfire_fraction"]
        return with_history(panel.population(fires, [year], season, frac, cfg["seed"]))

    def cell_xy(cell_id):
        return np.c_[grid.center_xy(*grid.rowcol_from_id(cell_id))]

    def with_history(df):
        if f.get("fire_history"):
            df["past_fires"] = fw.fire_history(
                cell_xy(fires["cell_id"].to_numpy()), fires["year"].to_numpy(), cell_xy(df["cell_id"].to_numpy()),
                df["year"].to_numpy(), f["density_bandwidth_m"],
            )
        return df

    if f.get("fire_history"):
        cand = [*cand, "past_fires"]

    rows, folds = fw.run(
        fw.make_folds(cfg["labels"]["years"], f["first_test_year"], f["last_test_year"]),
        build_train, build_population, cell_xy, cand, cfg, list(cfg["baseline_models"]),
        n_draws or f["n_draws"], f["drop_groups"], f["density_bandwidth_m"],
    )
    summ = fw.summarise(rows, f["bootstrap"], cfg["seed"])
    for d in ("metrics", "tables", "figures"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    rows.to_csv(rep / "tables" / "forward_years.csv", index=False)
    summ.to_csv(rep / "tables" / "forward.csv", index=False)
    res = {"n_draws": n_draws or f["n_draws"], "folds": folds,
           "n_test_fires": int(sum(m["n_test_fire"] for m in folds)),
           "summary": json.loads(summ.to_json(orient="records"))}
    (rep / "metrics" / "forward.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    fg.fig_forward(rows, summ, rep / "figures" / "forward.png")
    log.info("forward chaining, fire-weighted mean over years:\n%s", summ.round(3).to_string(index=False))


def _governorates_of(geometry) -> list[str | None]:
    """Governorate of one inside point of each polygon (grid CRS); None outside the study governorates."""
    import numpy as np

    grid = _grid()
    st, names = _static()
    c = geometry.representative_point()
    r, k = grid.rowcol(c.x.to_numpy(), c.y.to_numpy())
    gid = np.where(r >= 0, st[names.index("gov_id")][r, k], 0)
    govs = list(_region()["boundaries"]["points"])
    return [govs[int(g) - 1] if np.isfinite(g) and g > 0 else None for g in gid]


@app.command()
def progressions() -> None:
    """Past fires seen often enough by VIIRS to test a spread model (D-021). Needs `effis-burned`.

    Writes data/interim/progression_{fires,steps}.parquet, outputs/tables/progression_{fires,steps}.csv and
    outputs/metrics/progression.json.
    """
    import json

    import geopandas as gpd

    from chehili.data import firms as fm
    from chehili.spread import progression as pg

    cfg, grid, rep = load_config("spread")["progression"], _grid(), get_settings().outputs_dir
    hot = fm.filter_hotspots(fm.load_hotspots(_firms_files(cfg["firms_files"])))
    hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
    ba = gpd.read_parquet(_interim("effis_burnt_areas.parquet"))
    ba = ba[ba["checkable"]]  # inside the S-NPP record
    fires, steps = pg.build(ba, hot, cfg, cfg["test_years"])
    fires["governorate"] = _governorates_of(fires.geometry)
    fires.to_parquet(_data("interim", "progression_fires.parquet"))
    steps.to_parquet(_data("interim", "progression_steps.parquet"))
    for d in ("tables", "metrics"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    fires.drop(columns="geometry").round(3).to_csv(rep / "tables" / "progression_fires.csv", index=False)
    steps.round(2).to_csv(rep / "tables" / "progression_steps.csv", index=False)
    counts = fires.groupby(["country", "role", "tier"]).agg(n=("area_ha", "size"), area_ha=("area_ha", "sum"))
    res = {"rule": {k: v for k, v in cfg.items() if k != "firms_files"}, "n_fires": len(fires),
           "n_steps": len(steps), "by_country_role_tier": json.loads(counts.reset_index().to_json(orient="records"))}
    (rep / "metrics" / "progression.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("progressions:\n%s", counts.to_string())


@app.command("burn-scars")
def burn_scars(sensor: str = "s2", tiers: str = "A,B,C,S", workers: int = 4, limit: int = 0) -> None:
    """Burn scars at 20 m (s2) or 30 m (landsat) of the Tunisian wildland fires of EFFIS >= 30 ha (D-029, D-035).

    Tiers A, B, C come from `progressions`; S = smaller fires. Needs `effis-burned` and `progressions`.
    Writes data/scars/<sensor>/<effis_id>.tif (dNBR, severity), scars_<sensor>.gpkg and
    outputs/tables/scars_<sensor>.csv. Images already downloaded are not downloaded again. When the other
    sensor has been run, both tables get their agreement (`iou_sensors`) and warnings (`flags`).
    """
    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.data import gee
    from chehili.geo.grid import read_raster, write_raster
    from chehili.spread import scars as sc
    from chehili.spread.progression import WILDLAND

    cfg, crs = load_config("scars"), _grid().crs
    s, rule = cfg["sensors"][sensor], load_config("spread")["progression"]
    every = gpd.read_parquet(_interim("effis_burnt_areas.parquet")).to_crs(crs)
    big = gpd.read_parquet(_interim("progression_fires.parquet"))
    f = every[(every["country"] == "TN") & (every["area_ha"] >= cfg["min_area_ha"]) & every["checkable"]]
    f = f[f[WILDLAND].sum(axis=1, min_count=1) >= rule["min_wildland_pct"]]
    f = f.merge(big[["effis_id", "tier", "first_seen_utc", "observed_hours"]], on="effis_id", how="left")
    f["tier"], f["governorate"] = f["tier"].fillna("S"), _governorates_of(f.geometry)
    f = f[f["tier"].isin(tiers.split(",")) & (f["fire_date"].dt.year >= s["first_year"])].sort_values("fire_date")
    f = f.head(limit) if limit else f
    out = _data("scars", sensor)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "water").mkdir(exist_ok=True)
    gee.init()

    def job(fire):
        grid = sc.fire_grid(fire.geometry, crs, s["cell"], cfg["margin_m"])
        raw, wet = out / "raw" / f"{fire.effis_id}.tif", out / "water" / f"{fire.effis_id}.tif"
        if not raw.exists():
            img = sc.image(grid, *sc.windows(fire, cfg["window_days"]), sensor, cfg)
            gee.download(img, grid, sc.BANDS, raw, chunk=4, tile=512, workers=2)
        if not wet.exists():
            gee.download(sc.water_image(cfg), grid, ["water"], wet, tile=1024, workers=2)
        stack, _ = read_raster(raw, grid)
        water = read_raster(wet, grid)[0][0]
        if not np.isfinite(water).all():
            raise ValueError("water mask incomplete")
        days = (every["fire_date"] - fire.fire_date).dt.days.abs()
        others = every[(days <= cfg["window_days"]) & (every["effis_id"] != fire.effis_id)]
        others = list(others[others.intersects(fire.geometry.buffer(2 * cfg["margin_m"]))].geometry)
        dnbr, sev, row = sc.measure(fire, stack, water > 0.5, others, grid, cfg)
        write_raster(out / f"{fire.effis_id}.tif", grid, np.stack([dnbr, sev.astype("float32")]),
                     band_names=["dnbr", "severity"])
        return row, sc.polygon(sev, grid, fire.effis_id)

    rows, polys, failed = [], [], []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, fire): fire.effis_id for fire in f.itertuples()}
        for k in as_completed(futs):
            try:
                row, poly = k.result()
                rows.append(row)
                polys.append(poly)
            except Exception as e:  # reported below, never replaced by an empty scar
                failed.append(futs[k])
                log.error("scar %s failed: %s", futs[k], e)
    t = pd.DataFrame(rows).sort_values(["fire_date", "effis_id"])
    res = {sensor: gpd.GeoDataFrame(pd.concat(polys), crs=crs).merge(t, on="effis_id", how="right")}
    for k in cfg["sensors"]:
        if k != sensor and _data("scars", f"scars_{k}.gpkg").exists():
            res[k] = gpd.read_file(_data("scars", f"scars_{k}.gpkg"))
    iou = sc.sensor_iou(*res.values()) if len(res) == 2 else pd.Series(dtype=float)
    for k, g in res.items():
        if "near_ring" not in g:  # written before D-035: run that sensor again
            continue
        g["iou_sensors"] = g["effis_id"].map(iou).astype(float)
        g["flags"] = sc.flags(g, cfg)
        g.to_file(_data("scars", f"scars_{k}.gpkg"), driver="GPKG")
        tab = get_settings().outputs_dir / "tables" / f"scars_{k}.csv"
        g.drop(columns="geometry").to_csv(tab, index=False)
    warned = int((res[sensor]["flags"] != "").sum())
    log.info("%d scars, %d with a warning, %d failed %s", len(t), warned, len(failed), failed)


def _fuel_points():
    """Label points with satellite data whose cover is still the same, at most `per_class` of each (private)."""
    import geopandas as gpd
    import pandas as pd

    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    lab = load_config("fuel")["labels"]
    p = pd.DataFrame(gpd.read_parquet(_data("fuel", "points.parquet")).drop(columns="geometry"))
    n0 = p.groupby("veg").size()
    full = p[[*fm.EMBEDDING, *fm.SITE]].notna().all(axis=1)
    same = pd.Series([w in lab["still"][lb.GROUP[v]] for v, w in zip(p["veg"], p["worldcover"], strict=True)], p.index)
    log.info("points, with data, still the same cover:\n%s", pd.DataFrame(
        {"n": n0, "data": full.groupby(p["veg"]).sum(), "same": (full & same).groupby(p["veg"]).sum()}).to_string())
    return p[full & same].groupby("veg").head(lab["per_class"]).reset_index(drop=True)


@app.command("fuel-map")
def fuel_map(year: int | None = None, workers: int = 12) -> None:
    """Vegetation map at 20 m -> data/fuel/vegetation_YYYY_20m.tif (D-040). Needs `fuel-train`. Private.

    Bands: class (1-10 as in fuel/labels.py; 140 crops, 150 built-up, 180 water, 190/195 wetland) and certainty (%).
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import rasterio
    from rasterio.enums import Resampling

    from chehili.data import gee
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm
    from chehili.geo.grid import Grid

    cfg, g, tile = load_config("fuel"), _grid(), 1000
    year = year or cfg["year"]
    k = int(g.cell / 20 * 2)  # 25 fine cells = 2 coarse cells
    fine = Grid(g.crs, 20.0, g.x0, g.y0, g.width * k // 2, g.height * k // 2)
    st, names = _static()
    gov = st[names.index("gov_id")] > 0
    cols, clf = fm.models(cfg["labels"]["seed"])["embedding_linear"]
    p = _fuel_points()
    clf.fit(p[cols], p["veg"])
    gee.init()
    img = fm.map_image(cfg, year, *fm.linear_weights(clf), [lb.CLASSES.index(c) + 1 for c in clf.classes_])

    def inside(r, c, h, w):
        """Governorate mask of a window, from the 250 m grid."""
        i, j = (np.arange(r, r + h) * 2 // k), (np.arange(c, c + w) * 2 // k)
        return gov[np.ix_(i, j)]

    wins = [(r, c, min(tile, fine.height - r), min(tile, fine.width - c))
            for r in range(0, fine.height, tile) for c in range(0, fine.width, tile)]
    wins = [w for w in wins if inside(*w).any()]
    log.info("%d tiles of %d km", len(wins), tile * 20 // 1000)
    path = _data("fuel", f"vegetation_{year}_20m.tif")
    part = path.with_suffix(".part.tif")
    prof = {"driver": "GTiff", "height": fine.height, "width": fine.width, "count": 2, "dtype": "uint8", "nodata": 0,
            "crs": fine.crs, "transform": fine.transform, "compress": "deflate", "tiled": True, "BIGTIFF": "YES"}

    def job(w):
        a = gee._fetch_tile(img, fine, ["veg", "sure"], *w, 5)
        return w, np.where((a >= 0) & inside(*w), np.round(a), 0).astype("uint8")

    with rasterio.open(part, "w", **prof) as dst, ThreadPoolExecutor(workers) as ex:
        dst.descriptions = ("vegetation", "certainty_pct")
        for n, ((r, c, h, w), a) in enumerate(ex.map(job, wins), 1):
            dst.write(a, window=rasterio.windows.Window(c, r, w, h))
            if n % 20 == 0:
                log.info("%d / %d tiles", n, len(wins))
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.mode)
    part.replace(path)
    log.info("wrote %s", path)


@app.command("fuel-train")
def fuel_train() -> None:
    """Vegetation classifier for the fuel map, tested on whole 10 km squares (D-039). Needs the private labels.

    Writes data/fuel/points.parquet (private), outputs/tables/fuel_{scores,classes,confusion}.csv.
    """
    import geopandas as gpd
    import pandas as pd
    from sklearn import metrics as mt

    from chehili.data import gee
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg, grid = load_config("fuel"), _grid()
    lab, val, path = cfg["labels"], cfg["validation"], _data("fuel", "points.parquet")
    if not path.exists():
        govs = [g.lower().replace(" ", "_") for g in _region()["boundaries"]["points"]]
        stands = lb.read_stands(_data(lab["root"]), govs, lab["crs"], grid.crs)
        log.info("stands (ha):\n%s", (stands.area.groupby(stands["veg"]).sum() / 1e4).round().to_string())
        burned = gpd.read_parquet(_interim("effis_burnt_areas.parquet")).to_crs(grid.crs).geometry
        p = lb.candidates(stands, burned, lab["inside_m"], lab["spacing_m"], lab["seed"])
        p = p.groupby("veg").head(2 * lab["per_class"]).reset_index(drop=True)  # spare points for the check below
        gee.init()
        p = p.join(fm.sample(fm.feature_image(cfg, cfg["year"]), p.geometry))
        p["x"], p["y"] = p.geometry.x, p.geometry.y
        path.parent.mkdir(parents=True, exist_ok=True)
        p.to_parquet(path)
    p = _fuel_points()
    pred = fm.cross_validate(p, val["folds"], val["block_m"], lab["seed"])
    tab = get_settings().outputs_dir / "tables"
    broad = p["veg"].map(lb.BROAD)
    scores = pd.DataFrame([{"model": k, "points": len(p), "balanced_accuracy": mt.balanced_accuracy_score(p["veg"], v),
                            "macro_f1": mt.f1_score(p["veg"], v, average="macro"),
                            "balanced_accuracy_4_groups": mt.balanced_accuracy_score(broad, pd.Series(v).map(lb.BROAD))}
                           for k, v in pred.items()])
    scores.to_csv(tab / "fuel_scores.csv", index=False)
    rows = []
    for k, v in pred.items():
        a = mt.precision_recall_fscore_support(p["veg"], v, labels=lb.CLASSES, zero_division=0)
        rows.append(pd.DataFrame({"model": k, "veg": lb.CLASSES, "precision": a[0], "recall": a[1], "f1": a[2],
                                  "points": a[3]}))
    pd.concat(rows).to_csv(tab / "fuel_classes.csv", index=False)
    best = scores.sort_values("macro_f1")["model"].iloc[-1]
    cm = pd.DataFrame(mt.confusion_matrix(p["veg"], pred[best], labels=lb.CLASSES), lb.CLASSES, lb.CLASSES)
    cm.to_csv(tab / "fuel_confusion.csv", index_label=f"label (rows), {best} (columns)")
    log.info("scores:\n%s\n\n%s\n\n%s", scores.round(3).to_string(index=False),
             pd.concat(rows).pivot(index="veg", columns="model", values="f1").round(2).loc[lb.CLASSES].to_string(),
             cm.to_string())


@app.command()
def release() -> None:
    """Public data set -> release/chehili-data-<version>/ (D-038). Nothing is uploaded."""
    import shutil
    import tempfile

    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.danger import weather as wx
    from chehili.data import release as rl
    from chehili.data.gee import MONTHLY_BANDS
    from chehili.geo.grid import read_raster, write_raster

    cfg, grid, tables = load_config("release"), _grid(), get_settings().outputs_dir / "tables"
    out = get_settings().release_dir / f"chehili-data-{cfg['version']}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    private, season = cfg["private"], load_config("datasets")["labels"]["season_months"]
    st, names = _static()
    mask, _, hot = _fire_and_hotspots()
    gov = dict(enumerate(_region()["boundaries"]["points"], 1))

    heat = rl.steady_heat(hot, **cfg["steady_heat"])
    ev = rl.fire_events(pd.read_parquet(_interim("events.parquet")), st[names.index("gov_id")], gov, mask, grid, season,
                        heat)
    ev.to_parquet(out / "fire_events.parquet")
    ev.drop(columns="geometry").to_csv(out / "fire_events.csv", index=False)
    rl.detections(hot, ev["event"]).to_parquet(out / "detections.parquet", index=False)

    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires.to_file(out / "progression_fires.gpkg", driver="GPKG")
    pd.read_parquet(_interim("progression_steps.parquet")).to_csv(out / "progression_steps.csv", index=False)
    scars = {}
    for k in load_config("scars")["sensors"]:
        scars[k] = gpd.read_file(_data("scars", f"scars_{k}.gpkg"))
        scars[k].to_file(out / f"burn_scars_{k}.gpkg", driver="GPKG")
        rl.pack(out / f"burn_severity_{k}.zip",
                {f"{i}.tif": _data("scars", k, f"{i}.tif") for i in scars[k]["effis_id"]}, private)

    data = wx.load(_data("weather"))
    with tempfile.TemporaryDirectory() as t:
        tmp, files = Path(t), {}
        for y in sorted(set(data["days"].year)):
            files[f"fire_weather_{y}.parquet"] = tmp / f"{y}.parquet"
            rl.weather_year(data, y).to_parquet(tmp / f"{y}.parquet", index=False)
        rl.pack(out / "fire_weather_daily.zip", files, private)
        dist, dn = read_raster(_data("cube", "distances_250m.tif"), grid)
        keep = [n for n in names if n in rl.STATIC]  # lc_major comes from 2021: left out
        layers = [mask.astype("float32"), *(st[names.index(n)] for n in keep)]
        layers += [dist[dn.index(n)] for n in ("dist_crop_m", "dist_built_m")]
        write_raster(out / "static_250m.tif", grid, np.stack(layers).astype("float32"),
                     ["forest_mask", *keep, "dist_crop_m", "dist_built_m"])
        write_raster(tmp / "road.tif", grid, dist[dn.index("dist_road_m")], ["dist_road_m"])
        (tmp / "licence.txt").write_text(rl.ODBL, encoding="utf-8")
        rl.pack(out / "openstreetmap_odbl.zip",
                {"dist_road_250m.tif": tmp / "road.tif", "LICENCE.txt": tmp / "licence.txt"}, private)
    cubes = {p.name: p for p in _data("cube").glob("cube_[0-9]*.tif")}
    rl.pack(out / "monthly_predictors_250m.zip", cubes, private)
    pd.read_parquet(_interim("samples.parquet")).drop(columns=["dist_road_m", "lc_major"]).to_parquet(
        out / "monthly_samples.parquet", index=False)
    rl.pack(out / "reference_scores.zip", {f"{n}.csv": tables / f"{n}.csv" for n in
            ("daily", "daily_years", "forward", "forward_years")}, private, compress=True)

    rl.dictionary({"fire_events": rl.EVENTS, "detections": rl.DETECTIONS, "progression_fires": rl.PROGRESSION_FIRES,
                   "progression_steps": rl.PROGRESSION_STEPS, "burn_scars": rl.SCARS, "fire_weather_daily": rl.WEATHER,
                   "static_250m": rl.STATIC, "monthly_predictors_250m": rl.MONTHLY, "monthly_samples": rl.SAMPLES}
                  ).to_csv(out / "DICTIONARY.csv", index=False)
    missing = [set(fires.columns) - set(rl.PROGRESSION_FIRES) - {"geometry"},
               set(scars["s2"].columns) - set(rl.SCARS) - {"geometry"}, set(MONTHLY_BANDS) - set(rl.MONTHLY)]
    if any(missing):
        raise ValueError(f"columns without a description: {missing}")
    (out / "README.md").write_text(rl.card(cfg, ev, fires, scars, data["days"], sorted(cubes)), encoding="utf-8")
    (out / "LICENSE.txt").write_text(rl.LICENCE, encoding="utf-8")
    (out / "SHA256SUMS.txt").write_text(rl.checksums(out), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    log.info("%d files, %.0f MB in %s", len(list(out.iterdir())), size, out)


@app.command()
def review(data: bool = True) -> None:
    """Page to look at the packed data set before publishing -> release/review-<version>/index.html.

    Reads only the release folder. `--no-data` copies the page again without rebuilding the pictures.
    """
    import shutil

    from chehili.viz import review as rv

    version = load_config("release")["version"]
    root, assets = get_settings().release_dir, get_settings().outputs_dir.parent / "assets"
    out = root / f"review-{version}"
    out.mkdir(parents=True, exist_ok=True)
    if data:
        for c in rv.build(root / f"chehili-data-{version}", out):
            log.info("%-6s %s: %s %s", "ok" if c["ok"] else "LOOK", c["part"], c["text"], c["detail"])
    copies = {"ui/review.html": "index.html", "ui/review.js": "review.js", "brand/favicon.svg": "ui/favicon.svg",
              "vendor/leaflet/leaflet.js": "ui/leaflet.js", "vendor/leaflet/leaflet.css": "ui/leaflet.css"}
    same = ("ui/tokens.css", "ui/chehili.css", "ui/icons.js", "fonts/handjet.woff2", "fonts/rubik.woff2")
    for src, name in (copies | {n: n for n in same}).items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(assets / src, out / name)
    log.info("open %s in a browser", out / "index.html")


@app.command()
def boundaries() -> None:
    """Governorate polygons (geoBoundaries ADM1 via Earth Engine) -> data/raw/governorates.geojson."""
    import json

    from chehili.data import gee

    gee.init(get_settings().require("ee_project"))
    fc = gee.governorates(_region()).map(lambda f: f.simplify(50))
    out = _data("raw", "governorates.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fc.getInfo()), encoding="utf-8")
    log.info("wrote %s", out)


# --------------------------------------------------------------------------------------------------------
# fire behaviour (Phase B/C): weather of the fire days, Rothermel global sensitivity analysis
# --------------------------------------------------------------------------------------------------------
@app.command()
def weather(workers: int = 6) -> None:
    """Daily ERA5-Land weather for the Fire Weather Index -> data/weather/era5land_YYYY.npz."""
    from chehili.danger import weather as wx
    from chehili.data import gee

    gee.init()
    wx.download(_grid().lonlat_bbox(0), load_config("danger")["weather"], _data("weather"), workers)


@app.command("daily-danger")
def daily_danger() -> None:
    """Daily danger baselines on 1 km blocks in forward chaining (D-027). Needs `weather`, `events`, `cube`.

    Writes outputs/metrics/daily.json and tables/daily{,_years}.csv.
    """
    import json

    import pandas as pd

    from chehili.danger import daily as dd
    from chehili.danger import weather as wx
    from chehili.models.forward import summarise

    cfg, grid, rep = load_config("danger")["daily"], _grid(), get_settings().outputs_dir
    season = load_config("datasets")["labels"]["season_months"]
    mask, _, _ = _fire_and_hotspots()
    ev = pd.read_parquet(_interim("events.parquet"))
    ev = ev[(ev["cell_id"] >= 0) & ev["year"].between(*cfg["years"])]
    r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
    ev = ev[mask[r, c]]  # every forest fire start, not one per cell-month
    st, names = _static()
    layers = {**{n: st[i] for i, n in enumerate(names)}, **_extra()}
    layers = {n: layers[n] for n in dd.STATIC}
    blocks = dd.make_blocks(grid, mask, layers, cfg["block"])
    years = range(cfg["years"][0], cfg["years"][1] + 1)
    data = dd.Daily(grid, blocks, wx.load(_data("weather")), _data("cube"), years, season)
    fires = dd.fire_block_days(ev, blocks, grid, data.days, cfg)
    rows, calib = dd.run(data, fires, season, cfg)
    big = rows["metric"].str.endswith("_big")
    summ = pd.concat([
        summarise(rows[~big], cfg["bootstrap"], cfg["seed"], dd.REFERENCES),
        summarise(rows[big & (rows["n_big"] > 0)], cfg["bootstrap"], cfg["seed"], dd.REFERENCES, "n_big"),
    ], ignore_index=True)
    for d in ("metrics", "tables"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    rows.to_csv(rep / "tables" / "daily_years.csv", index=False)
    summ.to_csv(rep / "tables" / "daily.csv", index=False)
    n = rows.groupby("test_year")[["n_fire", "n_big"]].first()
    res = {"blocks": len(blocks.cells), "farthest_weather_cell_km": data.max_weather_km,
           "fires_per_year": n.to_dict(), "summary": json.loads(summ.to_json(orient="records")),
           "expected_vs_observed": calib.to_dict(orient="records")}
    (rep / "metrics" / "daily.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    cols = ["metric", "scorer", "mean", "lo", "hi", *[c for c in summ if c.startswith("vs_")]]
    log.info("daily danger:\n%s", summ[cols].round(3).to_string(index=False))


@app.command("fire-weather")
def fire_weather() -> None:
    """ERA5-Land hourly weather at forest fire starts (training years) and at random forest cell-days.

    -> data/interim/fire_weather.parquet with kind = fire | background, t2m_c, rh_pct,
    wind_10m_kmh, m1h_pct (Simard EMC).
    """
    import numpy as np
    import pandas as pd

    from chehili.data import gee
    from chehili.spread import moisture as mo

    cfg = load_config("spread")["fire_weather"]
    season = load_config("datasets")["labels"]["season_months"]
    grid = _grid()
    mask, fires, _ = _fire_and_hotspots()
    ev = pd.read_parquet(_interim("events.parquet")).set_index("event")
    f = fires[fires["year"].isin(cfg["years"])].copy()
    pts = pd.DataFrame(
        {
            "id": f["event"].to_numpy(),
            "lon": ev.loc[f["event"], "longitude"].to_numpy(),
            "lat": ev.loc[f["event"], "latitude"].to_numpy(),
            "time": pd.to_datetime(f["start"], utc=True).dt.normalize() + pd.Timedelta(hours=cfg["hour_utc"]),
            "kind": "fire",
        }
    )
    rng = np.random.default_rng(load_config("spread")["gsa"]["seed"])
    rows, cols = np.nonzero(mask)
    k = rng.integers(0, len(rows), cfg["background_samples"])
    lon, lat = grid.to_lonlat(*grid.center_xy(rows[k], cols[k]))
    days = pd.date_range(f"{min(cfg['years'])}-01-01", f"{max(cfg['years'])}-12-31", freq="D", tz="UTC")
    days = days[days.month.isin(season)]
    bg = pd.DataFrame(
        {
            "id": np.arange(len(k)) + 10_000_000,
            "lon": lon,
            "lat": lat,
            "time": days[rng.integers(0, len(days), len(k))] + pd.Timedelta(hours=cfg["hour_utc"]),
            "kind": "background",
        }
    )
    pts = pd.concat([pts, bg], ignore_index=True)
    gee.init()
    w = gee.point_weather(pts[["id", "lon", "lat", "time"]], cfg["dataset"], cfg["scale_m"])
    out = pts.merge(w, on="id", how="left")
    out["rh_pct"] = mo.relative_humidity(out["t2m_c"].to_numpy(), out["td2m_c"].to_numpy())
    out["m1h_pct"] = mo.dead_fuel_moisture(out["t2m_c"].to_numpy(), out["rh_pct"].to_numpy())["m1h"]
    missing = out["wind_10m_kmh"].isna().groupby(out["kind"]).sum().to_dict()
    log.info("no ERA5-Land value (kept as NaN): %s", missing)
    out.to_parquet(_interim("fire_weather.parquet"))
    log.info(
        "fire weather medians: %s",
        out.groupby("kind")[["t2m_c", "rh_pct", "wind_10m_kmh", "m1h_pct"]].median().round(1).to_dict(),
    )


def _gsa_one(code: str, spec: dict, empirical: dict, wx_fire, slope) -> dict:
    """One fuel model: Morris, Sobol, observed-condition percentiles (runs in a worker process)."""
    from chehili.spread import gsa

    factors = gsa.build_factors(spec["factors"], empirical)
    m = gsa.SurfaceFire(code)
    return {
        "morris": gsa.morris(m, factors, spec["morris_trajectories"], spec["morris_levels"], spec["outputs"],
                             spec["seed"]),
        "sobol": gsa.sobol(m, factors, spec["sobol_n"], spec["outputs"], spec["seed"]),
        "observed": gsa.observed_conditions(m, wx_fire, slope, factors, spec["seed"]),
    }


@app.command("spread-gsa")
def spread_gsa(workers: int = 4, sobol_n: int | None = None) -> None:
    """Morris + Sobol sensitivity of Rothermel spread rate and flame length (D-015).

    -> outputs/metrics/spread_gsa.json, outputs/tables/spread_gsa_{sobol,morris}.csv,
    outputs/figures/spread_gsa_sobol.png. Needs `fire-weather` first.
    """
    import json
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import pandas as pd

    from chehili.viz import figures as fg

    spec = dict(load_config("spread")["gsa"])
    if sobol_n:
        spec["sobol_n"] = sobol_n
    wx = pd.read_parquet(_interim("fire_weather.parquet"))
    wx_fire = wx[(wx["kind"] == "fire")].dropna(subset=["wind_10m_kmh", "m1h_pct"])
    mask = np.load(_interim("forest_mask.npy")) if _interim("forest_mask.npy").exists() else None
    if mask is None:
        mask, _, _ = _fire_and_hotspots()
    st, names = _static()
    slope = st[names.index("slope")][mask]
    slope = slope[np.isfinite(slope)]
    empirical = {
        "wind_10m_kmh": wx_fire["wind_10m_kmh"].to_numpy(),
        "m1h_pct": wx_fire["m1h_pct"].to_numpy(),
        "slope_deg": slope,
    }
    log.info("fire-day sample: %d fire starts; forest cells: %d", len(wx_fire), len(slope))
    res: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = {c: ex.submit(_gsa_one, c, spec, empirical, wx_fire, slope) for c in spec["fuel_models"]}
        for c, fut in futs.items():
            res[c] = fut.result()
            log.info("GSA %s done", c)
    sob = pd.concat([r["sobol"] for r in res.values()], ignore_index=True)
    mor = pd.concat([r["morris"] for r in res.values()], ignore_index=True)
    rep = get_settings().outputs_dir
    sob.to_csv(rep / "tables" / "spread_gsa_sobol.csv", index=False)
    mor.to_csv(rep / "tables" / "spread_gsa_morris.csv", index=False)
    q = [5, 25, 50, 75, 95]
    meta = {
        "spec": spec,
        "fire_weather": {
            kind: {c: dict(zip([f"p{v}" for v in q], np.nanpercentile(g[c], q).round(2).tolist(), strict=True))
                   for c in ["t2m_c", "rh_pct", "wind_10m_kmh", "m1h_pct"]}
            for kind, g in wx.groupby("kind")
        },
        "n_fire_starts": int(len(wx_fire)),
        "observed_conditions": {c: r["observed"] for c, r in res.items()},
        "sobol": sob.to_dict(orient="records"),
        "morris": mor.to_dict(orient="records"),
    }
    (rep / "metrics" / "spread_gsa.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fg.fig_spread_gsa(sob, rep / "figures" / "spread_gsa_sobol.png")
    top = sob[sob["output"] == "spread_rate_m_min"].sort_values("ST", ascending=False)
    top = top.groupby("fuel_model").head(3)[["fuel_model", "factor", "S1", "ST"]]
    log.info("top total-order factors (spread rate):\n%s", top.to_string(index=False))


if __name__ == "__main__":
    app()
