"""Earth Engine layers on the analysis grid: study area, static predictors, monthly predictors, burned area.

Every image is downloaded with the grid's exact `crs` + `crs_transform` + `dimensions`, so pixel (r, c) of
every file is the same 250 m cell. Masked pixels are written as NODATA (never as zeros).
Units are in band names or docstrings. Dataset IDs come from configs/datasets.yaml.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

from chehili.geo.grid import Grid, write_raster
from chehili.settings import get_settings, load_config

log = logging.getLogger(__name__)
NODATA = -9999.0

STATIC_BANDS = [
    "aoi",
    "gov_id",
    "elevation",
    "slope",
    "northness",
    "eastness",
    "tpi",
    "frac_tree",
    "frac_shrub",
    "frac_grass",
    "frac_crop",
    "frac_built",
    "forest_frac",
    "lc_major",
    "pop_log",
]
# GLC_FCS30D classes behind each land-cover fraction (same names as the WorldCover ones in STATIC_BANDS)
GLC_CLASSES = {
    "frac_tree": [51, 52, 61, 62, 71, 72, 81, 82, 91, 92],
    "frac_shrub": [120, 121, 122],
    "frac_grass": [130, 140, 150, 152, 153],  # grassland and sparse vegetation
    "frac_crop": [10, 11, 12, 20],
    "frac_built": [190],
}
LANDCOVER_BANDS = [*GLC_CLASSES, "forest_frac"]
MONTHLY_BANDS = [
    "t2m",
    "t2m_max",
    "rh",
    "vpd",
    "hotdry_days",
    "wind",
    "swvl1",
    "ssrd",
    "precip",
    "spi3",
    "rain_wet",
    "lst_day",
    "ndvi",
    "ndvi_anom",
    "nbr",
]


def init(project: str | None = None):
    import ee

    ee.Initialize(project=project or get_settings().require("ee_project"))
    return ee


def _ds() -> dict:
    return load_config("datasets")["ee"]


def governorates(region: dict):
    """FeatureCollection of the configured governorates, each with property gov_id = 1..n (config order)."""
    import ee

    adm1 = ee.FeatureCollection(region["boundaries"]["collection"]).filter(
        ee.Filter.eq(region["boundaries"]["filter"]["property"], region["boundaries"]["filter"]["value"])
    )
    feats = []
    for i, (name, (lon, lat)) in enumerate(region["boundaries"]["points"].items(), start=1):
        f = adm1.filterBounds(ee.Geometry.Point([lon, lat])).first()
        feats.append(ee.Feature(f).set({"gov_id": i, "gov_name": name}))
    return ee.FeatureCollection(feats)


# --------------------------------------------------------------------------------------------------------
# static predictors
# --------------------------------------------------------------------------------------------------------
def landcover_image(grid: Grid, year: int):
    """GLC_FCS30D land-cover fractions (0-1) of one year, 2000-2022 (LANDCOVER_BANDS)."""
    import ee

    if not 2000 <= year <= 2022:
        raise ValueError(f"GLC_FCS30D annual maps cover 2000-2022, not {year}")
    col = ee.ImageCollection(_ds()["glc_fcs30d"])
    m = col.mosaic().select(f"b{year - 1999}").setDefaultProjection(col.first().projection())
    fr = [
        m.remap(v, [1] * len(v), 0)
        .toFloat()
        .reduceResolution(ee.Reducer.mean(), maxPixels=1024)
        .reproject(crs=grid.crs, crsTransform=grid.crs_transform)
        .rename(k)
        for k, v in GLC_CLASSES.items()
    ]
    return ee.Image.cat([*fr, fr[0].add(fr[1]).rename("forest_frac")])


def landcover_at_points(lon, lat, year: int, chunk: int = 4000) -> np.ndarray:
    """GLC_FCS30D class of `year` at points (EPSG:4326 degrees): the 30 m pixel that holds each point, 0 where none."""
    import ee

    if not 2000 <= year <= 2022:
        raise ValueError(f"GLC_FCS30D annual maps cover 2000-2022, not {year}")
    col = ee.ImageCollection(_ds()["glc_fcs30d"])
    proj = col.first().projection()
    img = col.mosaic().select(f"b{year - 1999}").setDefaultProjection(proj).unmask(0).toInt().rename("glc")
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(len(lon), -1, int)
    for i in range(0, len(lon), chunk):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]), {"k": k})
                                   for k, (a, b) in enumerate(zip(lon[i:i + chunk], lat[i:i + chunk], strict=True), i)])
        got = img.reduceRegions(fc, ee.Reducer.first().setOutputs(["glc"]), crs=proj).getInfo()["features"]
        for f in got:
            v = f["properties"].get("glc")
            out[f["properties"]["k"]] = -1 if v is None else int(v)
        log.info("GLC_FCS30D %d: %d / %d points", year, min(i + chunk, len(lon)), len(lon))
    if (out < 0).any():
        raise RuntimeError(f"no GLC_FCS30D value at {(out < 0).sum()} points")
    return out


def static_image(grid: Grid, region: dict):
    """Static predictors (see STATIC_BANDS).

    elevation m, slope deg (computed at 30 m then averaged), northness/eastness = cos/sin(aspect),
    tpi m = elevation - mean elevation within 1 km, WorldCover class fractions 0-1 (forest_frac = tree+shrub),
    lc_major = majority WorldCover class, pop_log = log1p(people per km2, WorldPop 2020).
    """
    import ee

    ds = _ds()
    target = {"crs": grid.crs, "crsTransform": grid.crs_transform}

    def agg(img, reducer, max_px=1024):
        return img.reduceResolution(reducer, maxPixels=max_px).reproject(**target)

    govs = governorates(region)
    aoi = ee.Image(0).paint(govs, 1).rename("aoi")
    gov_id = ee.Image(0).paint(govs, "gov_id").rename("gov_id")

    dem = ee.Image(ds["dem"]).select("elevation")
    terrain = ee.Terrain.products(dem)
    asp = terrain.select("aspect").multiply(np.pi / 180)
    elev = agg(dem.toFloat(), ee.Reducer.mean())
    slope = agg(terrain.select("slope"), ee.Reducer.mean())
    north = agg(asp.cos(), ee.Reducer.mean())
    east = agg(asp.sin(), ee.Reducer.mean())
    tpi = elev.subtract(elev.focalMean(radius=1000, kernelType="circle", units="meters")).reproject(**target)

    wc = ee.ImageCollection(ds["worldcover"]).first().select("Map")
    fr = {
        k: agg(wc.eq(v).toFloat(), ee.Reducer.mean())
        for k, v in {
            "frac_tree": 10,
            "frac_shrub": 20,
            "frac_grass": 30,
            "frac_crop": 40,
            "frac_built": 50,
        }.items()
    }
    forest = fr["frac_tree"].add(fr["frac_shrub"]).rename("forest_frac")
    lc_major = agg(wc, ee.Reducer.mode()).rename("lc_major")

    pop_col = (
        ee.ImageCollection(ds["worldpop"])
        .filter(ee.Filter.eq("country", "TUN"))
        .filter(ee.Filter.eq("year", 2020))
        .select("population")
    )
    # mosaic() drops the native 100 m projection; restore it so reduceResolution averages correctly
    # R2025A is settlement-constrained: unsettled pixels are masked, i.e. 0 people (checked 2026-12-05).
    # Fill them with 0 on land (WorldCover footprint) only.
    pop_proj = pop_col.first().projection()
    land = wc.neq(80).reproject(pop_proj)
    pop = pop_col.mosaic().unmask(0).updateMask(land).setDefaultProjection(pop_proj)
    # people per 100 m pixel -> people per km2 (x100), then averaged to 250 m
    pop_log = agg(pop.multiply(100), ee.Reducer.mean()).add(1).log()

    img = ee.Image.cat(
        [
            aoi,
            gov_id,
            elev.rename("elevation"),
            slope.rename("slope"),
            north.rename("northness"),
            east.rename("eastness"),
            tpi.rename("tpi"),
            *[fr[k].rename(k) for k in ["frac_tree", "frac_shrub", "frac_grass", "frac_crop", "frac_built"]],
            forest,
            lc_major,
            pop_log.rename("pop_log"),
        ]
    )
    return img.toFloat()


# --------------------------------------------------------------------------------------------------------
# monthly predictors
# --------------------------------------------------------------------------------------------------------
def _fill_gaps(img, radius_px: int = 3):
    """Fill masked pixels with a focal mean computed at the image's native resolution (coast, clouds)."""
    proj = img.projection()
    filled = img.focalMean(radius=radius_px, kernelType="square", units="pixels", iterations=2)
    return img.unmask(filled.reproject(proj)).setDefaultProjection(proj)


def _magnus_es_hpa(t_c):
    """Saturation vapour pressure (hPa) over water, Magnus formula (Alduchov & Eskridge 1996)."""
    return t_c.multiply(17.625).divide(t_c.add(243.04)).exp().multiply(6.1094)


def month_availability(year: int, month: int) -> dict[str, int]:
    """Number of source images in (year, month) per dataset; used to refuse incomplete months."""
    import ee

    ds = _ds()
    s = ee.Date.fromYMD(year, month, 1)
    e = s.advance(1, "month")
    return ee.Dictionary(
        {
            "era5": ee.ImageCollection(ds["era5"]).filterDate(s, e).size(),
            "chirps": ee.ImageCollection(ds["chirps"]).filterDate(s, e).size(),
            "lst": ee.ImageCollection(ds["lst"]).filterDate(s, e).size(),
            "ndvi": ee.ImageCollection(ds["ndvi"]).filterDate(s, e).size(),
            "days": e.difference(s, "day").round(),
        }
    ).getInfo()


def assert_month_complete(year: int, month: int) -> None:
    """Raise if any source is missing days for the month (it would otherwise come out as zeros or gaps)."""
    a = month_availability(year, month)
    days = int(a["days"])
    problems = []
    if a["era5"] < days:
        problems.append(f"ERA5-Land {a['era5']}/{days} days")
    if a["chirps"] < days:
        problems.append(f"CHIRPS {a['chirps']}/{days} days")
    if a["lst"] < days - 3:  # MODIS daily files can miss a few days; more means the month is not published
        problems.append(f"MOD11A1 {a['lst']}/{days} days")
    if a["ndvi"] < 1:
        problems.append("MOD13Q1 no composite")
    if problems:
        raise RuntimeError(f"{year}-{month:02d} incomplete: " + "; ".join(problems))


def _land_surface(year: int, month: int, past_only: dict | None):
    """(lst_day, [ndvi, ndvi_anom, nbr]) of `monthly_image` before its gaps are filled: masked where no clear image."""
    import ee

    ds = _ds()
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")

    # --- MODIS LST (Terra), QC bits 0-1 <= 1 ---
    lst_c = ee.ImageCollection(ds["lst"]).filterDate(start, end)

    def lst_ok(img):
        qc = img.select("QC_Day").bitwiseAnd(3)
        return img.select("LST_Day_1km").updateMask(qc.lte(1)).multiply(0.02).subtract(273.15)

    lst = lst_c.map(lst_ok).mean().rename("lst_day").setDefaultProjection(lst_c.first().projection())

    # --- MODIS NDVI / NBR (16-day, SummaryQA <= 1) ---
    vi_all = ee.ImageCollection(ds["ndvi"])

    def vi_ok(img):
        ok = img.select("SummaryQA").lte(1)
        ndvi = img.select("NDVI").multiply(1e-4)
        nir = img.select("sur_refl_b02").toFloat()
        swir2 = img.select("sur_refl_b07").toFloat()
        nbr = nir.subtract(swir2).divide(nir.add(swir2))
        return ee.Image.cat([ndvi.rename("ndvi"), nbr.rename("nbr")]).updateMask(ok)

    vi_proj = vi_all.first().projection()
    if past_only:
        # D-028. A composite is stamped with its first day and covers 16 days: keep the last two that END inside
        # the month, so no image of the sample month is used. Baseline: the same window in the years before.
        s, e = ee.Date(end).advance(-47, "day"), ee.Date(end).advance(-15, "day")
        vi = vi_all.filterDate(s, e).map(vi_ok).mean()
        ndvi_clim = ee.ImageCollection(
            [
                vi_all.filterDate(s.advance(-k, "year"), e.advance(-k, "year")).map(vi_ok).select("ndvi").mean()
                for k in range(1, past_only["baseline_years"] + 1)
            ]
        ).mean()
    else:  # submitted version: month by first day, baseline 2003-2019
        vi = vi_all.filterDate(start, end).map(vi_ok).mean()
        ndvi_clim = (
            vi_all.filter(ee.Filter.calendarRange(2003, 2019, "year"))
            .filter(ee.Filter.calendarRange(month, month, "month"))
            .map(vi_ok)
            .select("ndvi")
            .mean()
        )
    vi_m = ee.Image.cat(
        [vi.select("ndvi"), vi.select("ndvi").subtract(ndvi_clim).rename("ndvi_anom"), vi.select("nbr")]
    ).setDefaultProjection(vi_proj)
    return lst, vi_m


def monthly_image(year: int, month: int, past_only: dict | None = None):
    """Predictors for calendar month (year, month). Used as inputs for samples of the FOLLOWING month.

    t2m, t2m_max (degC): monthly mean of daily mean / daily max 2 m temperature (ERA5-Land).
    rh (%): daily RH from daily-mean T and dew point (Magnus), monthly mean.
    vpd (kPa): daily es(T) - e(Td), monthly mean.  hotdry_days: days with es(Tmax) - e(Td) > 4 kPa.
    wind (m/s): monthly mean of |(u, v)| of daily-mean components (underestimates gusts; stated in docs).
    swvl1 (m3/m3), ssrd (MJ m-2 day-1).
    precip (mm, CHIRPS v3 monthly sum), spi3 (z-score of the 3-month sum vs 1991-2020, same end month),
    rain_wet (mm, Oct(y-1)..Mar(y)).
    lst_day (degC, MOD11A1, QC bits 0-1 <= 1), ndvi (MOD13Q1, SummaryQA <= 1), ndvi_anom (vs 2003-2019 same
    month), nbr ((NIR - SWIR2)/(NIR + SWIR2), MOD13Q1 b02/b07).
    past_only ({baseline_years: n}, D-028): vegetation from composites that end inside the month, and ndvi_anom
    against the n years before instead of 2003-2019.
    """
    import ee

    ds = _ds()
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")

    # --- ERA5-Land daily aggregates ---
    era = ee.ImageCollection(ds["era5"]).filterDate(start, end)

    def daily(img):
        t = img.select("temperature_2m").subtract(273.15)
        tmax = img.select("temperature_2m_max").subtract(273.15)
        td = img.select("dewpoint_temperature_2m").subtract(273.15)
        e = _magnus_es_hpa(td)
        es = _magnus_es_hpa(t)
        es_max = _magnus_es_hpa(tmax)
        rh = e.divide(es).multiply(100).min(100)
        vpd = es.subtract(e).divide(10)
        vpd_max = es_max.subtract(e).divide(10)
        u = img.select("u_component_of_wind_10m")
        v = img.select("v_component_of_wind_10m")
        return ee.Image.cat(
            [
                t.rename("t2m"),
                tmax.rename("t2m_max"),
                rh.rename("rh"),
                vpd.rename("vpd"),
                vpd_max.gt(4).rename("hotdry_days"),
                u.hypot(v).rename("wind"),
                img.select("volumetric_soil_water_layer_1").rename("swvl1"),
                img.select("surface_solar_radiation_downwards_sum").divide(1e6).rename("ssrd"),
            ]
        )

    d = era.map(daily)
    era_m = ee.Image.cat(
        [
            d.select(["t2m", "t2m_max", "rh", "vpd", "wind", "swvl1", "ssrd"]).mean(),
            d.select("hotdry_days").sum(),
        ]
    )
    era_m = _fill_gaps(era_m.setDefaultProjection(era.first().projection()))

    # --- CHIRPS v3 (daily images are date labels: sum them) ---
    ch = ee.ImageCollection(ds["chirps"]).select("precipitation")
    ch_proj = ch.first().projection()
    precip = ch.filterDate(start, end).sum()

    def sum3(y, m):
        e_ = ee.Date.fromYMD(y, m, 1).advance(1, "month")
        return ch.filterDate(e_.advance(-3, "month"), e_).sum()

    p3 = sum3(year, month)
    clim = ee.ImageCollection([sum3(y, month) for y in range(1991, 2021)])
    spi3 = p3.subtract(clim.mean()).divide(clim.reduce(ee.Reducer.stdDev()).max(1e-3))
    rain_wet = ch.filterDate(ee.Date.fromYMD(year - 1, 10, 1), ee.Date.fromYMD(year, 4, 1)).sum()
    ch_m = _fill_gaps(
        ee.Image.cat(
            [precip.rename("precip"), spi3.rename("spi3"), rain_wet.rename("rain_wet")]
        ).setDefaultProjection(ch_proj)
    )

    lst, vi_m = _land_surface(year, month, past_only)
    return ee.Image.cat([era_m, ch_m, _fill_gaps(lst), _fill_gaps(vi_m)]).select(MONTHLY_BANDS).toFloat()


FILLED_BANDS = ["lst_day", "ndvi", "ndvi_anom", "nbr"]


def filled_image(year: int, month: int, past_only: dict | None = None):
    """One band `filled` (bits 0 to 3 = FILLED_BANDS): the bit is 1 where `monthly_image` had no clear image, so its
    value is a mean of nearby pixels (`_fill_gaps`, D-047)."""
    import ee

    lst, vi = _land_surface(year, month, past_only)
    gap = [i.select(b).mask().unmask(0, False).eq(0).multiply(2**k)
           for k, (i, b) in enumerate([(lst, "lst_day"), *((vi, b) for b in FILLED_BANDS[1:])])]
    return ee.Image.cat(gap).reduce(ee.Reducer.sum()).toInt16().rename("filled")


def filled_flags(bits: np.ndarray, cube: np.ndarray) -> np.ndarray:
    """Bits of `filled_image` as (bands, rows, cols) uint8 beside the cube layers of FILLED_BANDS: 1 = filled,
    0 = observed, 255 = the cube has no value there."""
    if not np.isfinite(bits).all():
        raise ValueError("cells without a flag")
    out = np.stack([(bits.astype(int) >> k) & 1 for k in range(len(FILLED_BANDS))]).astype("uint8")
    out[~np.isfinite(cube)] = 255
    return out


ERA5_HOURLY_BANDS = [
    "temperature_2m",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
]


def point_weather(points, dataset: str, scale_m: float, chunk: int = 300):
    """ERA5-Land hourly values at points and times.

    `points`: DataFrame with columns id, lon, lat (EPSG:4326) and time (UTC, tz-aware, on the hour).
    Returns id + t2m_c, td2m_c (degC), wind_10m_kmh. A point without data (ERA5-Land is land-only, ~9 km
    cells) keeps NaN; nothing is filled.
    """
    import ee
    import pandas as pd

    col = ee.ImageCollection(dataset).select(ERA5_HOURLY_BANDS)
    out = []
    for i in range(0, len(points), chunk):
        part = points.iloc[i : i + chunk]
        feats = [
            ee.Feature(
                ee.Geometry.Point([float(r.lon), float(r.lat)]),
                {"id": int(r.id), "t": int(pd.Timestamp(r.time).timestamp() * 1000)},
            )
            for r in part.itertuples()
        ]

        def sample(f):
            t = ee.Date(f.get("t"))
            img = ee.Image(col.filterDate(t, t.advance(1, "hour")).first())
            return f.set(img.reduceRegion(ee.Reducer.first(), f.geometry(), scale_m))

        info = ee.FeatureCollection(feats).map(sample).getInfo()
        rows = [ft["properties"] for ft in info["features"]]
        out.append(pd.DataFrame(rows))
        log.info("ERA5-Land hourly: %d / %d points", min(i + chunk, len(points)), len(points))
    df = pd.concat(out, ignore_index=True)
    for b in ERA5_HOURLY_BANDS:
        if b not in df:
            df[b] = np.nan
    res = pd.DataFrame({"id": df["id"].astype(int)})
    res["t2m_c"] = df["temperature_2m"].astype(float) - 273.15
    res["td2m_c"] = df["dewpoint_temperature_2m"].astype(float) - 273.15
    res["wind_10m_kmh"] = np.hypot(
        df["u_component_of_wind_10m"].astype(float), df["v_component_of_wind_10m"].astype(float)
    ) * 3.6
    return res


# burned-area products: collection key in configs/datasets.yaml and burn-date band name
BURNED_PRODUCTS = {"modis": ("burned", "BurnDate"), "viirs": ("burned_viirs", "Burn_Date")}


def burned_months_available(year: int, months: list[int], product: str = "modis") -> list[int]:
    import ee

    col = ee.ImageCollection(_ds()[BURNED_PRODUCTS[product][0]])
    sizes = ee.List(
        [
            col.filterDate(
                ee.Date.fromYMD(year, m, 1), ee.Date.fromYMD(year, m, 1).advance(1, "month")
            ).size()
            for m in months
        ]
    ).getInfo()
    return [m for m, n in zip(months, sizes, strict=True) if n > 0]


def burned_image(year: int, months: list[int], product: str = "modis"):
    """Monthly burned flag for MCD64A1 ("modis") or VNP64A1 ("viirs"), bands 'ba_MM'.

    1 = burn date in the month, 0 = mapped land without burn, masked (NODATA) = water or no valid
    observation. Both products mask unburned pixels in the burn-date band; the QA band (bit 0 land,
    bit 1 valid data) tells unburned land apart from unmapped pixels (checked 2026-12-05).
    Only pass months returned by `burned_months_available`.
    """
    import ee

    key, band = BURNED_PRODUCTS[product]
    col = ee.ImageCollection(_ds()[key])
    bands = []
    for m in months:
        s = ee.Date.fromYMD(year, m, 1)
        img = ee.Image(col.filterDate(s, s.advance(1, "month")).first())
        mapped = img.select("QA").bitwiseAnd(3).eq(3)
        # Built from the QA band: a flag derived from the burn-date band itself comes back fully masked
        # when resampled to the grid by getDownloadURL (tested 2026-12-05), even after unmask(0).
        flag = mapped.multiply(0).where(img.select(band).gt(0), 1).updateMask(mapped)
        bands.append(flag.rename(f"ba_{m:02d}"))
    return ee.Image.cat(bands).toFloat()


# --------------------------------------------------------------------------------------------------------
# download on the grid
# --------------------------------------------------------------------------------------------------------
def _fetch_tile(
    img, grid: Grid, bands: list[str], r0: int, c0: int, h: int, w: int, retries: int
) -> np.ndarray:
    """Download one (h, w) window of the grid starting at (r0, c0); returns (bands, h, w) float32."""
    import rasterio

    x0 = grid.x0 + c0 * grid.cell
    y0 = grid.y0 - r0 * grid.cell
    params = {
        "bands": bands,
        "crs": grid.crs,
        "crs_transform": [grid.cell, 0.0, x0, 0.0, -grid.cell, y0],
        "dimensions": f"{w}x{h}",
        "format": "GEO_TIFF",
    }
    for attempt in range(retries):
        try:
            url = img.select(bands).unmask(NODATA, False).getDownloadURL(params)
            r = requests.get(url, timeout=600)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            content = r.content
            if content[:2] == b"PK":  # zipped
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    content = z.read(next(n for n in z.namelist() if n.endswith(".tif")))
            with rasterio.MemoryFile(content) as mem, mem.open() as src:
                if src.shape != (h, w):
                    raise ValueError(f"tile shape {src.shape} != {(h, w)}")
                if not np.allclose([src.transform.c, src.transform.f], [x0, y0]):
                    raise ValueError(f"tile origin {src.transform} != {(x0, y0)}")
                return src.read().astype("float32")
        except Exception as exc:  # network / EE compute errors: retry with backoff
            if attempt == retries - 1 or "memory limit" in str(exc) or "too large" in str(exc):
                raise
            wait = 10 * (attempt + 1)
            log.warning("tile (%d,%d) %s failed (%s); retry in %ss", r0, c0, bands, exc, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download(
    img,
    grid: Grid,
    bands: list[str],
    path: Path,
    chunk: int = 5,
    tile: int | None = None,
    workers: int = 6,
    retries: int = 4,
) -> Path:
    """Download `bands` of `img` on `grid` and write one multi-band COG at `path` (NODATA = NaN).

    `tile` (cells) splits the grid into windows to stay under Earth Engine's interactive limits;
    windows share the grid's exact transform, so the mosaic is pixel-identical to a single download.
    """
    from concurrent.futures import ThreadPoolExecutor

    tile_h = tile or grid.height
    tile_w = tile or grid.width
    windows = [
        (r0, c0, min(tile_h, grid.height - r0), min(tile_w, grid.width - c0))
        for r0 in range(0, grid.height, tile_h)
        for c0 in range(0, grid.width, tile_w)
    ]
    data = np.full((len(bands), grid.height, grid.width), np.nan, dtype="float32")
    jobs = [(i, win) for i in range(0, len(bands), chunk) for win in windows]

    def run(job):
        i, (r0, c0, h, w) = job
        return i, r0, c0, _fetch_tile(img, grid, bands[i : i + chunk], r0, c0, h, w, retries)

    with ThreadPoolExecutor(workers) as ex:
        for i, r0, c0, a in ex.map(run, jobs):
            data[i : i + a.shape[0], r0 : r0 + a.shape[1], c0 : c0 + a.shape[2]] = a
    data[data <= NODATA + 1] = np.nan
    write_raster(path, grid, data, band_names=bands)
    log.info("wrote %s %s (%d requests)", path, data.shape, len(jobs))
    return path


def embeddings_at_points(x, y, year: int, crs: str, cell: float = 20.0, chunk: int = 500,
                         workers: int = 4) -> np.ndarray:
    """AlphaEarth embedding (points x 64) of `year` at map coordinates `x`, `y` in `crs` (metres), NaN where none.

    Mean of the 10 m pixels of the `cell` metre pixel that holds each point (lattice at multiples of `cell`),
    normalised to unit length: the values of the Source Cooperative 20 m files within their 8-bit coding (D-059).
    """
    from concurrent.futures import ThreadPoolExecutor

    import ee
    from rasterio.warp import transform

    bands = [f"A{i:02d}" for i in range(64)]
    lon, lat = transform(crs, "EPSG:4326", list(map(float, x)), list(map(float, y)))
    box = ee.Geometry.Rectangle([min(lon) - 0.01, min(lat) - 0.01, max(lon) + 0.01, max(lat) + 0.01])
    col = ee.ImageCollection(_ds()["alphaearth"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01").filterBounds(box)
    grid = {"crs": crs, "crsTransform": [cell, 0, 0, 0, -cell, 0]}
    img = (col.mosaic().setDefaultProjection(ee.Projection(crs, [10, 0, 0, 0, -10, 0]))
           .reduceResolution(ee.Reducer.mean(), maxPixels=16).reproject(**grid))
    out = np.full((len(lon), 64), np.nan, "float32")

    def job(i: int) -> None:
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([a, b]), {"k": k})
                                   for k, (a, b) in enumerate(zip(lon[i:i + chunk], lat[i:i + chunk], strict=True), i)])
        for tries in range(5):
            try:
                got = img.reduceRegions(fc, ee.Reducer.first(), tileScale=4, **grid).getInfo()["features"]
                break
            except ee.EEException:
                if tries == 4:
                    raise
                time.sleep(10 * (tries + 1))
        for f in got:
            pr = f["properties"]
            if all(b in pr and pr[b] is not None for b in bands):
                out[pr["k"]] = [pr[b] for b in bands]

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(job, range(0, len(lon), chunk)), 1):
            if n % 10 == 0:
                log.info("AlphaEarth %d: %d / %d points", year, min(n * chunk, len(lon)), len(lon))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def canopy_at_points(x, y, crs: str, cell: float = 20.0, chunk: int = 500, workers: int = 4):
    """Canopy height at map coordinates (D-061): `eth` (ETH 2020, m, pixel under the point), `meta_mean` (Meta 1 m mean
    height in the `cell` square around the point, m) and `meta_tc2` (share of its pixels of 2 m or more).
    NaN where none."""
    from concurrent.futures import ThreadPoolExecutor

    import ee
    import pandas as pd
    from rasterio.warp import transform

    lon, lat = transform(crs, "EPSG:4326", list(map(float, x)), list(map(float, y)))
    eth = ee.Image(_ds()["canopy_eth"]).rename("eth")
    col = ee.ImageCollection(_ds()["canopy_meta"])
    meta = col.mosaic().setDefaultProjection(col.first().projection())
    meta = ee.Image.cat([meta.rename("meta_mean"), meta.gte(2).rename("meta_tc2")])
    out = pd.DataFrame(np.nan, index=range(len(lon)), columns=["eth", "meta_mean", "meta_tc2"])

    def job(i: int) -> None:
        pts = list(enumerate(zip(lon[i:i + chunk], lat[i:i + chunk], strict=True), i))
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([a, b]), {"k": k}) for k, (a, b) in pts])
        sq = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([a, b]).buffer(cell / 2).bounds(), {"k": k})
                                   for k, (a, b) in pts])
        for tries in range(5):
            try:
                g1 = eth.reduceRegions(fc, ee.Reducer.first().setOutputs(["eth"]), scale=10).getInfo()["features"]
                g2 = meta.reduceRegions(sq, ee.Reducer.mean(), scale=1.2, tileScale=4).getInfo()["features"]
                break
            except ee.EEException:
                if tries == 4:
                    raise
                time.sleep(10 * (tries + 1))
        for f in g1 + g2:
            pr = f["properties"]
            for c in out.columns:
                if pr.get(c) is not None:
                    out.loc[pr["k"], c] = float(pr[c])

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(job, range(0, len(lon), chunk)), 1):
            if n % 10 == 0:
                log.info("canopy: %d / %d points", min(n * chunk, len(lon)), len(lon))
    return out


def fuel_model_inputs(x, y, crs: str, cgls_year: int, regime: dict, map_years: list[int], chunk: int = 500,
                      workers: int = 4):
    """Inputs of the fuel models at map coordinates (D-062): `map_mm` (CHIRPS mean annual precipitation over
    `map_years`), `p_<m>` and `t_<m>` (ERA5-Land mean precipitation, mm, and temperature, degC, of each regime month
    over `regime["years"]`) and `cgls` (CGLS-LC100 discrete class of `cgls_year`). NaN where none."""
    from concurrent.futures import ThreadPoolExecutor

    import ee
    import pandas as pd
    from rasterio.warp import transform

    ds = _ds()
    lon, lat = transform(crs, "EPSG:4326", list(map(float, x)), list(map(float, y)))
    y0, y1 = regime["years"]
    era = ee.ImageCollection(ds["era5_monthly"]).filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")
    era_proj = era.first().projection()
    bands = []
    for m in regime["months"]:
        c = era.filter(ee.Filter.calendarRange(m, m, "month"))
        bands += [c.select("total_precipitation_sum").mean().multiply(1000).rename(f"p_{m}"),
                  c.select("temperature_2m").mean().subtract(273.15).rename(f"t_{m}")]
    climate = ee.Image.cat(bands).setDefaultProjection(era_proj)
    a, b = map_years
    chirps = ee.ImageCollection(ds["chirps"]).filterDate(f"{a}-01-01", f"{b + 1}-01-01")
    rain = chirps.select("precipitation").sum().divide(b - a + 1).rename("map_mm") \
        .setDefaultProjection(chirps.first().projection())
    cgls = ee.ImageCollection(ds["cgls_lc100"]).filter(ee.Filter.eq("system:index", str(cgls_year))).first() \
        .select("discrete_classification").rename("cgls")
    first = ee.Reducer.first()
    parts = [(climate, era_proj, first), (rain, chirps.first().projection(), first.setOutputs(["map_mm"])),
             (cgls, cgls.projection(), first.setOutputs(["cgls"]))]
    cols = ["map_mm", *[f"{k}_{m}" for m in regime["months"] for k in ("p", "t")], "cgls"]
    out = pd.DataFrame(np.nan, index=range(len(lon)), columns=cols)

    def job(i: int) -> None:
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([p, q]), {"k": k})
                                   for k, (p, q) in enumerate(zip(lon[i:i + chunk], lat[i:i + chunk], strict=True), i)])
        for img, proj, reducer in parts:
            for tries in range(5):
                try:
                    got = img.reduceRegions(fc, reducer, crs=proj).getInfo()["features"]
                    break
                except ee.EEException:
                    if tries == 4:
                        raise
                    time.sleep(10 * (tries + 1))
            for f in got:
                pr = f["properties"]
                for c in cols:
                    if pr.get(c) is not None:
                        out.loc[pr["k"], c] = float(pr[c])

    with ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(job, range(0, len(lon), chunk)), 1):
            if n % 10 == 0:
                log.info("fuel model inputs: %d / %d points", min(n * chunk, len(lon)), len(lon))
    return out
