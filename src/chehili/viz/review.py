"""Local page to look at a packed data set before it is published. Reads only the files of the release folder.

Writes plain scripts and pictures next to a copy of assets/ui/review.{html,js}, so the page opens without a server.
"""

# ruff: noqa: E501
from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.warp import Resampling, calculate_default_transform, reproject
from scipy.spatial import cKDTree
from shapely.geometry import mapping, shape

SEQ = ["#e4eef1", "#9cc7d3", "#4c97ab", "#0f6b84", "#06394a"]
DIV = ["#a8481a", "#e2a17c", "#efefef", "#7fb3c4", "#0f5a70"]
SEVERITY = {1: "#fdd0a2", 2: "#fd8d3c", 3: "#d9480f", 4: "#7f2704", 255: "#8fa197"}
CLASSES = {"gov_id", "forest_mask"}
SIGNED = {"spi3", "ndvi_anom", "tpi", "northness", "eastness"}
WEATHER = {"fwi": (0, 100), "t2m_c": (-5, 50), "rh_pct": (0, 100), "wind_max_kmh": (0, 100), "rain24_mm": (0, 60),
           "dc": (0, 1500)}


def _js(path: Path, name: str, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"window.{name}={json.dumps(data, separators=(',', ':'), ensure_ascii=False)};", encoding="utf-8")


def _rows(d: pd.DataFrame) -> dict:
    """Column name -> list; times as text, missing as null."""
    out = {}
    for c in d:
        v = d[c]
        if pd.api.types.is_datetime64_any_dtype(v):
            v = v.dt.strftime("%Y-%m-%d %H:%M")
        elif pd.api.types.is_float_dtype(v):
            v = v.astype(float).round(4)
        out[c] = v.astype(object).where(v.notna(), None).tolist()
    return out


def _ramp(colors: list[str]) -> np.ndarray:
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors], float)
    t = np.linspace(0, len(colors) - 1, 255)
    return np.stack([np.interp(t, range(len(colors)), rgb[:, k]) for k in range(3)], 1).round().astype("uint8")


def _png(path: Path, idx: np.ndarray, palette: np.ndarray) -> None:
    """Picture of class numbers: 0 = transparent, k = colour k - 1 of `palette`."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(idx.astype("uint8"), "P")
    img.putpalette(np.vstack([[0, 0, 0], palette]).astype("uint8").ravel().tolist())
    img.save(path, transparency=0, optimize=True)


class _Web:
    """Moves rasters of one grid to web-map coordinates."""

    def __init__(self, src, cell: float | None = None):
        self.src = {"src_transform": src.transform, "src_crs": src.crs}
        self.t, self.w, self.h = calculate_default_transform(src.crs, 3857, src.width, src.height, *src.bounds,
                                                             resolution=cell)
        b = gpd.GeoSeries.from_xy([self.t.c, self.t.c + self.w * self.t.a], [self.t.f + self.h * self.t.e, self.t.f],
                                  crs=3857).to_crs(4326)
        self.bounds = [[round(p.y, 6), round(p.x, 6)] for p in b]

    def __call__(self, a: np.ndarray, how=Resampling.nearest, nodata=np.nan) -> np.ndarray:
        out = np.full((self.h, self.w), nodata, a.dtype)
        reproject(a, out, **self.src, dst_transform=self.t, dst_crs=3857, src_nodata=nodata, dst_nodata=nodata,
                  resampling=how)
        return out


def _geo(g: gpd.GeoSeries, simplify: float) -> list:
    g = g.simplify(simplify).to_crs(4326)
    return [None if s is None or s.is_empty else _round(mapping(s)) for s in g]


def _round(m: dict) -> dict:
    def f(c):
        return [round(c[0], 5), round(c[1], 5)] if isinstance(c[0], float) else [f(x) for x in c]
    return {"type": m["type"], "coordinates": f(m["coordinates"])}


def hot_places(ev: pd.DataFrame, det: pd.DataFrame, radius_m: float = 500) -> pd.DataFrame:
    """One row per place marked `steady_heat`, the most active first."""
    d = det[det["event"].isin(ev.loc[ev["steady_heat"], "event"])].reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=["longitude", "latitude", "governorate", "days", "winter_days", "events", "frp_mw"])
    g = gpd.GeoSeries.from_xy(d["longitude"], d["latitude"], crs=4326).to_crs(32632)
    xy, left, out = np.c_[g.x, g.y], set(range(len(d))), []
    near = cKDTree(xy).query_ball_point(xy, 2 * radius_m)
    day, winter = d["time_utc"].dt.strftime("%Y%m%d"), d["time_utc"].dt.month.isin([11, 12, 1, 2, 3, 4])
    for i in sorted(left, key=lambda i: -len(near[i])):
        if i in left:
            k = sorted(left & set(near[i]))
            left -= set(k)
            out.append({"longitude": d["longitude"][k].median(), "latitude": d["latitude"][k].median(),
                        "governorate": ev.set_index("event").at[d["event"][i], "governorate"], "days": day[k].nunique(),
                        "winter_days": day[k][winter[k]].nunique(), "events": d["event"][k].nunique(), "frp_mw": d["frp_mw"][k].median()})
    out = pd.DataFrame(out)
    return out[out["days"] >= 5].sort_values("days", ascending=False)


def build(rel: Path, out: Path) -> list[dict]:
    """Write the data of the page under `out`/d, /r and /sev. Returns the automatic checks."""
    checks: list[dict] = []

    def check(part: str, text: str, ok, detail: str = "") -> None:
        checks.append({"part": part, "text": text, "ok": bool(ok), "detail": detail})

    # --- files
    sums = [x.split("  ") for x in (rel / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()]
    bad = [n for s, n in sums if hashlib.file_digest((rel / n).open("rb"), "sha256").hexdigest() != s]
    here = {p.name for p in rel.iterdir()} - {"SHA256SUMS.txt"}
    check("Files", "Every file matches its checksum and none is extra", not bad and here == {n for _, n in sums}, ", ".join(bad))

    # --- fires
    ev = gpd.read_parquet(rel / "fire_events.parquet").drop(columns="geometry")
    det = pd.read_parquet(rel / "detections.parquet")
    n = det.groupby("event").size()
    check("Fires", "Every fire has a place, a date and a governorate", ev.notna().all().all() and ev["event"].is_unique)
    check("Fires", "Detections add up to the number given for each fire", (n.reindex(ev["event"]).to_numpy() == ev["n_detections"]).all())
    t = det.groupby("event")["time_utc"].agg(["min", "max"]).reindex(ev["event"])
    check("Fires", "First and last detection agree with the fire dates",
          (t["min"].to_numpy() == ev["start_utc"]).all() and (t["max"].to_numpy() == ev["last_utc"]).all())
    if "fire_id" in ev:  # from 0.2 on
        same = det["fire_id"].to_numpy() == det["event"].map(ev.set_index("event")["fire_id"]).to_numpy()
        check("Fires", "Every fire has its own id, and its detections carry it", ev["fire_id"].is_unique and same.all())
    csv = pd.read_csv(rel / "fire_events.csv")
    check("Fires", "The CSV and Parquet files hold the same fires", (csv["event"].to_numpy() == ev["event"].to_numpy()).all())
    rep, heat = hot_places(ev, det), ev["steady_heat"]
    check("Fires", "No forest fire sits on a place with steady heat (industry, waste)", not (heat & ev["in_forest"]).any())
    check("Fires", "No event outside the forest is a place with steady heat (industry, waste)", not heat.any(),
          f"{int(heat.sum())} events at {len(rep)} places are marked steady_heat: look at them in the Fires view")
    single = ev["in_forest"] & ev["in_season"] & (ev["n_detections"] == 1)
    unsure = ev["in_forest"] & ev["in_season"] & ev["unchecked_type"]
    _js(out / "d/fires.js", "FIRES", _rows(ev))
    _js(out / "d/detections.js", "DETECTIONS", _rows(det[["event", "time_utc", "longitude", "latitude", "frp_mw"]]))
    _js(out / "d/places.js", "PLACES", _rows(rep))

    # --- scars
    scars = {}
    for k in ("s2", "landsat"):
        g = gpd.read_file(rel / f"burn_scars_{k}.gpkg")
        g["flags"] = g["flags"].fillna("")
        z = zipfile.ZipFile(rel / f"burn_severity_{k}.zip")
        names = {x[:-4] for x in z.namelist()}
        diff, box = [], []
        for r in g.itertuples():
            with rasterio.open(io.BytesIO(z.read(f"{r.effis_id}.tif"))) as src:
                sev, web = np.nan_to_num(src.read(2), nan=255).astype("uint8"), _Web(src)
                diff.append(abs(np.isin(sev, (1, 2, 3, 4)).sum() * src.res[0] ** 2 / 1e4 - r.scar_ha))
            s = web(sev, nodata=0)
            idx = np.zeros_like(s)
            for j, c in enumerate(SEVERITY, 1):
                idx[s == c] = j
            rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in SEVERITY.values()])
            _png(out / f"sev/{k}/{r.effis_id}.png", idx, rgb)
            box.append(web.bounds)
        name = {"s2": "Sentinel-2", "landsat": "Landsat"}[k]
        check("Burn scars", f"{name}: one severity raster per scar, same area as the table",
              names == set(g["effis_id"]) and max(diff) < 0.1, f"largest difference {max(diff):.2f} ha")
        check("Burn scars", f"{name}: outlines are valid", g.geometry.dropna().is_valid.all())
        warn, empty = int((g["flags"] != "").sum()), int((g["scar_ha"] == 0).sum())
        check("Burn scars", f"{name}: no scar with a warning", warn == 0, f"{warn} of {len(g)} have a warning, {empty} are empty")
        late = int((g["fire_date"] > "2026-10-02").sum())
        check("Burn scars", f"{name}: every scar has its full 60 days of images after the fire", late == 0, f"{late} are provisional")
        d = _rows(pd.DataFrame(g.drop(columns="geometry")))
        scars[k] = {**d, "shape": _geo(g.geometry, 10), "box": box}
    _js(out / "d/scars.js", "SCARS", scars)

    # --- growth
    f = gpd.read_file(rel / "progression_fires.gpkg")
    st = pd.read_csv(rel / "progression_steps.csv")
    check("Fire growth", "The area seen never shrinks from one pass to the next", (st["new_ha"] > -0.01).all())
    check("Fire growth", "Passes are in time order",
          all(pd.to_datetime(x, utc=True).is_monotonic_increasing for _, x in st.groupby("effis_id")["time_utc"]))
    check("Fire growth", "Every fire was seen by VIIRS", (f["n_overpasses"] > 0).all(), f"{int((f['n_overpasses'] == 0).sum())} have an outline only")
    pd_ = pd.read_parquet(rel / "progression_detections.parquet")
    pd_["effis_id"] = pd_["effis_id"].astype(str)  # text in parquet, read as a number from the CSV
    st["effis_id"] = st["effis_id"].astype(str)
    per = pd_.groupby(["effis_id", "overpass"]).agg(n=("time_utc", "size"), sat=("satellite", "first"))
    both = st.set_index(["effis_id", "overpass"])[["n_detections", "satellite"]].join(per, how="outer")
    check("Fire growth", "The detections add up to the passes of every fire",
          both["n"].eq(both["n_detections"]).all() and both["sat"].eq(both["satellite"]).all(),
          f"{int((both['n'] != both['n_detections']).sum())} passes differ")
    st["time_utc"] = pd.to_datetime(st["time_utc"], utc=True, format="ISO8601")
    pd_["time_utc"] = pd.to_datetime(pd_["time_utc"], utc=True)
    _js(out / "d/growth.js", "GROWTH", {
        **_rows(pd.DataFrame(f.drop(columns="geometry"))), "shape": _geo(f.geometry, 20),
        "steps": {str(k): _rows(x[["time_utc", "satellite", "n_detections", "seen_ha", "new_ha"]]) for k, x in st.groupby("effis_id")},
        "points": {str(k): _rows(x[["time_utc", "satellite", "longitude", "latitude", "frp_mw"]].round({"longitude": 5, "latitude": 5, "frp_mw": 1}))
                   for k, x in pd_.groupby("effis_id")}})

    # --- weather
    z = zipfile.ZipFile(rel / "fire_weather_daily.zip")
    w = pd.concat([pd.read_parquet(io.BytesIO(z.read(x))) for x in sorted(z.namelist())], ignore_index=True)
    days = pd.DatetimeIndex(w["date"].unique())
    cells = w.loc[w["date"] == days[0], ["latitude", "longitude"]].round(1)
    check("Weather", "No day and no cell is missing", len(w) == len(days) * len(cells) and w.notna().all().all()
          and (np.diff(days) == np.timedelta64(1, "D")).all(), f"{len(days)} days, {len(cells)} cells")
    real = w["t2m_c"].between(-15, 52).all() and w["rh_pct"].between(0, 100).all() and w["rain24_mm"].between(0, 400).all()
    check("Weather", "Temperature, humidity and rain stay in a possible range", real,
          f"{w['t2m_c'].min():.0f} to {w['t2m_c'].max():.0f} °C, up to {w['rain24_mm'].max():.0f} mm of rain in a day")
    check("Weather", "The drought code stays on its usual scale (below 1500)", w["dc"].max() < 1500,
          f"highest {w['dc'].max():.0f}: known, it never restarts in the dry south")
    for k, (a, b) in WEATHER.items():
        q = np.clip(np.round((w[k].to_numpy() - a) / (b - a) * 255), 0, 255).astype("uint8")
        _js(out / f"d/wx_{k}.js", f"WX_{k}", base64.b64encode(q.tobytes()).decode())

    # --- rasters
    layers = {}

    def picture(path: str, name: str, a: np.ndarray, web: _Web, lim: tuple[float, float]) -> None:
        a = web(a.astype("float32"), Resampling.nearest if name in CLASSES else Resampling.average)
        q = np.clip((a - lim[0]) / (lim[1] - lim[0]), 0, 1) * 254 + 1
        _png(out / path, np.where(np.isfinite(a), np.round(np.nan_to_num(q)), 0), _ramp(DIV if name in SIGNED else SEQ))

    def limits(name: str, a: np.ndarray) -> tuple[float, float]:
        v = a[np.isfinite(a)]
        lo, hi = (v.min(), v.max()) if name in CLASSES else np.percentile(v, [1, 99])
        if name in SIGNED:
            lo, hi = -max(-lo, hi), max(-lo, hi)
        return (float(lo), float(hi)) if hi > lo else (float(lo), float(lo) + 1)

    with rasterio.open(rel / "static_250m.tif") as src:
        web, inside, names = _Web(src), src.read(src.descriptions.index("gov_id") + 1) > 0, src.descriptions
        forest = src.read(1) > 0
        geo = [(shape(s), int(v)) for s, v in shapes(src.read(2).astype("uint8"), src.read(2) > 0, transform=src.transform)]
        gov = gpd.GeoDataFrame({"id": [v for _, v in geo]}, geometry=[s for s, _ in geo], crs=src.crs).dissolve("id")
        miss = []
        for i, b in enumerate(names, 1):
            a = np.where(inside, src.read(i), np.nan)
            miss.append(1 - np.isfinite(a[inside]).mean())
            layers[b] = limits(b, a)
            picture(f"r/static/{b}.png", b, a, web, layers[b])
        check("Rasters", "Fixed layers have a value in every cell of the ten governorates", max(miss) == 0,
              f"worst: {names[int(np.argmax(miss))]}, {100 * max(miss):.2f} % empty")
        shape0, crs0 = src.shape, src.crs
    z = zipfile.ZipFile(rel / "openstreetmap_odbl.zip")
    with rasterio.open(io.BytesIO(z.read("dist_road_250m.tif"))) as src:
        a = np.where(inside, src.read(1), np.nan)
        layers["dist_road_m"] = limits("dist_road_m", a)
        picture("r/static/dist_road_m.png", "dist_road_m", a, web, layers["dist_road_m"])
    z, months, same, worst = zipfile.ZipFile(rel / "monthly_predictors_250m.zip"), [], True, (0.0, "")
    files = sorted(z.namelist())
    look = [f for f in files if f[-6:-4] in ("04", "07", "09")][::4]  # scale of each layer from a spread of months
    stack = [rasterio.open(io.BytesIO(z.read(x))).read() for x in look]
    with rasterio.open(io.BytesIO(z.read(files[0]))) as src:
        bands = src.descriptions
    for i, b in enumerate(bands):
        layers[b] = limits(b, np.stack([np.where(inside, s[i], np.nan)[::4, ::4] for s in stack]))
    del stack
    small = None
    for name in files:
        with rasterio.open(io.BytesIO(z.read(name))) as src:
            same &= src.shape == shape0 and src.crs == crs0 and src.descriptions == bands
            small, data = small or _Web(src, 1250), src.read()
        months.append(name[5:12])
        for i, b in enumerate(bands):
            gap = 1 - np.isfinite(data[i][forest & inside]).mean()
            worst = max(worst, (gap, f"{b} {months[-1]}"))
            picture(f"r/{months[-1]}/{b}.png", b, np.where(inside, data[i], np.nan), small, layers[b])
    years = sorted({m[:4] for m in months})
    check("Rasters", "Six months for every year, all on the same grid", same and len(months) == 6 * len(years), f"{len(months)} months, {years[0]} to {years[-1]}")
    check("Rasters", "Monthly layers are complete in the forest (gaps below 1 %)", worst[0] < 0.01, f"largest gap {100 * worst[0]:.1f} %: {worst[1]}")

    # --- samples and scores
    s = pd.read_parquet(rel / "monthly_samples.parquet")
    back = (s["year"] * 12 + s["month"]) - (s["pred_year"] * 12 + s["pred_month"])
    check("Samples", "Predictors always come from the month before", (back == 1).all())
    known = s[s["label"] == 1]
    check("Samples", "Every fire sample is a published forest fire", known["event"].isin(ev.loc[ev["in_forest"], "event"]).all(),
          f"{len(known)} fires, {int((s['label'] == 0).sum())} points without fire")
    r, c = s["cell_id"] // shape0[1], s["cell_id"] % shape0[1]
    t0 = web.src["src_transform"]
    p = gpd.GeoSeries.from_xy(t0.c + (c + 0.5) * t0.a, t0.f + (r + 0.5) * t0.e, crs=crs0).to_crs(4326)
    _js(out / "d/samples.js", "SAMPLES", {"lon": p.x.round(5).tolist(), "lat": p.y.round(5).tolist(),
                                         **_rows(s[["year", "month", "label"]])})
    daily = {}
    if (rel / "daily_samples.parquet").exists():  # from 0.2 on
        daily = {f"{k}.parquet": pd.read_parquet(rel / f"{k}.parquet") for k in ("daily_samples", "daily_fire_months")}
        d, m = daily.values()
        fd, md = d.loc[d["label"] == 1, ["block_id", "date"]], m.loc[m["is_fire"], ["block_id", "date"]]
        check("Samples", "Both daily tables hold the same fire days", np.array_equal(fd, md), f"{len(fd)} fire days, {len(d) - len(fd)} without fire")
        gap = [c for c in d if d[c].isna().any() and c not in ("log_history", "n_detections")]
        check("Samples", "No predictor of the daily table is empty (fire history: only in the first year)",
              not gap and set(d.loc[d["log_history"].isna(), "date"].dt.year) == {d["date"].dt.year.min()}, ", ".join(gap))
    z = zipfile.ZipFile(rel / "reference_scores.zip")
    scores = {x: _rows(pd.read_csv(io.BytesIO(z.read(f"{x}.csv")))) for x in ("daily", "forward")}

    tables = {"fire_events.parquet": ev, "detections.parquet": det, "burn_scars_s2.gpkg": gpd.read_file(rel / "burn_scars_s2.gpkg"),
              "burn_scars_landsat.gpkg": gpd.read_file(rel / "burn_scars_landsat.gpkg"), "progression_fires.gpkg": f,
              "progression_steps.csv": st, "progression_detections.parquet": pd_, "fire_weather_daily.zip": w, "monthly_samples.parquet": s, **daily}
    tables = {k: {"rows": len(v), "head": _rows(pd.DataFrame(v.drop(columns="geometry", errors="ignore")).head(6))} for k, v in tables.items()}
    dic = pd.read_csv(rel / "DICTIONARY.csv")
    meaning = dict(zip(dic["column"], dic["meaning"], strict=True))
    _js(out / "d/meta.js", "META", {
        "version": rel.name.rsplit("-", 1)[-1], "checks": checks, "readme": (rel / "README.md").read_text(encoding="utf-8"),
        "files": [{"name": x.name, "bytes": x.stat().st_size} for x in sorted(rel.iterdir())], "tables": tables, "dictionary": _rows(dic),
        "gov": _geo(gov.geometry, 300), "static": [*names, "dist_road_m"], "monthly": list(bands), "months": months,
        "layers": {k: {"lim": v, "signed": k in SIGNED, "text": meaning.get(k, "Distance to roads (m), OpenStreetMap.")} for k, v in layers.items()},
        "box": web.bounds, "box_small": small.bounds, "seq": SEQ, "div": DIV, "severity": SEVERITY, "scores": scores,
        "single": int(single.sum()), "unchecked": int(unsure.sum()),
        "wx": {"day0": f"{days[0]:%Y-%m-%d}", "n": len(days), "lat": cells["latitude"].tolist(), "lon": cells["longitude"].tolist(),
               "vars": {k: {"lim": v, "text": meaning[k]} for k, v in WEATHER.items()}}})
    return checks
