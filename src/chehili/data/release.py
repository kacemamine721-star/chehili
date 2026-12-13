"""Pack the public data set: open formats, a data card, a dictionary and checksums (D-038).

Every file is named here explicitly; folders are never copied as a whole. Layers made from OpenStreetMap go to their
own archive because their licence is ODbL, not CC BY 4.0. Archives are flat files (Zenodo has no folders).
"""

# ruff: noqa: E501  (the data card is text)
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

EVENTS = {
    "event": "Fire number, the same in `detections`. Can change between versions.",
    "start_utc": "First VIIRS detection (UTC). The fire started at that moment or before.",
    "last_utc": "Last detection (UTC). Not the end of the fire.",
    "longitude": "Centre of the strongest pixel of the first overpass, WGS 84. Precision about 375 m.",
    "latitude": "See longitude.",
    "governorate": "Governorate of the 250 m cell.",
    "in_forest": "The cell is at least 20 % forest or shrub in the 2011 map. False: mostly farm fires.",
    "in_season": "May to October, the months used by the models.",
    "n_detections": "Number of detections. 1 = seen once, cannot be confirmed.",
    "frp_sum_mw": "Sum of the fire radiative power of the detections (MW).",
    "observed_hours": "Hours between the first and the last detection.",
    "unchecked_type": "At least one near-real-time detection, for which NASA gives no fire type yet.",
    "steady_heat": "True = the place is hot on many nights: probably industry or burning waste, not a vegetation fire. Leave it out.",
}
DETECTIONS = {
    "event": "Fire number in `fire_events`.",
    "time_utc": "Overpass time (UTC).",
    "longitude": "Pixel centre, WGS 84.",
    "latitude": "Pixel centre, WGS 84.",
    "frp_mw": "Fire radiative power (MW).",
    "scan_km": "Pixel size across the track (km).",
    "track_km": "Pixel size along the track (km).",
    "confidence": "n = nominal, h = high. Low confidence is removed.",
    "daynight": "D = day, N = night.",
    "source": "FIRMS product (SP = standard, NRT = near real time).",
}
WEATHER = {
    "date": "Day.",
    "latitude": "Centre of the ERA5-Land cell (0.1 degree).",
    "longitude": "Centre of the ERA5-Land cell (0.1 degree).",
    "t2m_c": "Air temperature at 11 UTC, noon in Tunisia (degrees C).",
    "rh_pct": "Relative humidity at 11 UTC, noon in Tunisia (%).",
    "wind_kmh": "Wind speed at 11 UTC, noon in Tunisia (km/h).",
    "wind_max_kmh": "Strongest hourly wind between 10 and 17 UTC (km/h).",
    "rain24_mm": "Rain of the 24 hours before 11 UTC (mm).",
    "swvl1": "Water in the top 7 cm of soil at 11 UTC (m3/m3).",
    "ffmc": "Fine Fuel Moisture Code.",
    "dmc": "Duff Moisture Code.",
    "dc": "Drought Code.",
    "isi": "Initial Spread Index.",
    "bui": "Buildup Index.",
    "fwi": "Fire Weather Index.",
}

PROGRESSION_FIRES = {
    "effis_id": "Fire number in EFFIS.",
    "country": "TN or DZ (fires near the border).",
    "fire_date": "Start date in EFFIS.",
    "final_date": "Last update date in EFFIS, not the end of the fire.",
    "area_ha": "Area in EFFIS (ha).",
    "wildland_pct": "Share of forest, shrub and other natural land in EFFIS (%).",
    "role": "test = 2026, keep it out of any calibration. calibration = earlier years.",
    "n_overpasses": "Satellite passes with a detection.",
    "growth_steps": "Passes in which the fire clearly grew.",
    "seen_share": "Share of the EFFIS outline covered by detected pixels.",
    "n_detections": "VIIRS detections.",
    "first_seen_utc": "First detection (UTC).",
    "observed_hours": "Hours between the first and the last detection.",
    "satellites": "FIRMS satellite codes: N = Suomi-NPP, others NOAA-20 and NOAA-21 (from 2020 at the earliest).",
    "tier": "A = growth can be tested between passes, B = a few steps, C = final outline only.",
    "governorate": "Governorate, empty outside the ten.",
}
PROGRESSION_STEPS = {
    "overpass": "Pass number in the fire.",
    "time_utc": "Time of the pass (UTC).",
    "satellite": "FIRMS satellite code.",
    "n_detections": "Detections of the pass.",
    "frp_mw": "Fire radiative power of the pass (MW).",
    "seen_ha": "Area of all pixels detected so far, inside the outline (ha). Pixels are 375 m or wider.",
    "new_ha": "Part of it that is new in this pass (ha).",
    "effis_id": "Fire number in EFFIS.",
}
PROGRESSION_DETECTIONS = {
    "effis_id": "Fire number in EFFIS, as in `progression_fires`. A detection near two fires is listed for each.",
    "overpass": "Pass number in the fire, as in `progression_steps`.",
    "time_utc": "Overpass time (UTC).",
    "satellite": "FIRMS satellite code: N = Suomi-NPP, N20 = NOAA-20, N21 = NOAA-21.",
    "longitude": "Pixel centre, WGS 84.",
    "latitude": "Pixel centre, WGS 84.",
    "frp_mw": "Fire radiative power (MW).",
    "scan_km": "Pixel size across the track (km).",
    "track_km": "Pixel size along the track (km).",
    "confidence": "n = nominal, h = high. Low confidence is removed.",
    "daynight": "D = day, N = night.",
    "source": "FIRMS product (SP = standard, NRT = near real time).",
}
SCARS = {
    "effis_id": "Fire number in EFFIS; the same number names the raster in burn_severity_*.zip.",
    "fire_date": "Start date in EFFIS.",
    "governorate": "Governorate, empty outside the ten.",
    "tier": "See progression_fires. S = 30 to 200 ha, no progression.",
    "effis_ha": "Area in EFFIS (ha).",
    "scar_ha": "Area measured here (ha).",
    "outside_effis_ha": "Part of the scar outside the EFFIS outline (ha).",
    "unknown_share": "Share of the EFFIS outline without a clear image.",
    "iou_effis": "Overlap with the EFFIS outline (0 to 1).",
    "unburned_inside_effis": "Share of the EFFIS outline that did not burn.",
    "near_ring": "The unburned reference had to be taken right beside the fire.",
    "offset": "dNBR of the unburned surroundings, already subtracted.",
    "n_pre": "Clear images before the fire (median).",
    "n_post": "Clear images after the fire (median).",
    "sev1_ha": "Low severity (ha), dNBR 0.10 to 0.27.",
    "sev2_ha": "Moderate-low severity (ha), 0.27 to 0.44.",
    "sev3_ha": "Moderate-high severity (ha), 0.44 to 0.66.",
    "sev4_ha": "High severity (ha), above 0.66.",
    "iou_sensors": "Overlap between the Sentinel-2 and Landsat scars, when both exist.",
    "flags": "Warnings. Empty = none. Look at the scar before using it if there is one.",
}
STATIC = {
    "forest_mask": "1 = at least 20 % forest or shrub in 2011.",
    "gov_id": "Governorate: " + ", ".join(f"{i} {n}" for i, n in enumerate(
        ("Jendouba", "Beja", "Le Kef", "Siliana", "Bizerte", "Kasserine", "Zaghouan", "Kairouan", "Nabeul", "Ben Arous"),
        1)) + ".",
    "elevation": "Metres (SRTM).",
    "slope": "Degrees, computed at 30 m then averaged.",
    "northness": "Cosine of the aspect.",
    "eastness": "Sine of the aspect.",
    "tpi": "Elevation minus the mean within 1 km (m).",
    "frac_tree": "Share of trees in 2011 (GLC_FCS30D).",
    "frac_shrub": "Share of shrub in 2011.",
    "frac_grass": "Share of grass and sparse vegetation in 2011.",
    "frac_crop": "Share of crops in 2011.",
    "frac_built": "Share of built-up land in 2011.",
    "forest_frac": "Trees + shrub in 2011.",
    "pop_log": "log(1 + people per km2), WorldPop 2020: later than most fires.",
    "dist_crop_m": "Distance to crops (m).",
    "dist_built_m": "Distance to built-up land (m).",
}
MONTHLY = {
    "t2m": "Mean temperature (degrees C, ERA5-Land).",
    "t2m_max": "Mean of the daily maximum temperature (degrees C).",
    "rh": "Mean relative humidity (%).",
    "vpd": "Mean vapour pressure deficit (kPa).",
    "hotdry_days": "Days with a vapour pressure deficit above 4 kPa.",
    "wind": "Mean wind (m/s).",
    "swvl1": "Top-soil water (m3/m3).",
    "ssrd": "Solar radiation (MJ per m2 and day).",
    "precip": "Rain of the month (mm, CHIRPS v3).",
    "spi3": "Rain of three months as a z-score against 1991-2020.",
    "rain_wet": "Rain from October to March (mm).",
    "lst_day": "Daytime surface temperature (degrees C, MODIS Terra).",
    "ndvi": "Vegetation index from images that end inside the month (MODIS Terra).",
    "ndvi_anom": "NDVI minus the mean of the 9 years before.",
    "nbr": "Normalized burn ratio from the same images.",
}
SAMPLES = {
    "cell_id": "Cell of the 250 m grid: row x number of columns + column.",
    "year": "Year of the fire month.",
    "month": "Fire month.",
    "event": "Fire number, empty without fire.",
    "start": "First detection (UTC), empty without fire.",
    "n_hotspots": "Number of detections, empty without fire.",
    "label": "1 = fire, 0 = no fire.",
    "pred_year": "Year of the monthly predictors.",
    "pred_month": "Month of the predictors: the month before the fire month.",
}
ODBL = """Distance to roads (m), 250 m grid. Made from OpenStreetMap.
(c) OpenStreetMap contributors. Open Database License 1.0: https://opendatacommons.org/licenses/odbl/1-0/
The road network is the one of 2026, later than most fires.
"""
LICENCE = """Chehili data set, (c) 2026 Amine Kacem. DOI: https://doi.org/{doi}
Creative Commons Attribution 4.0 International: https://creativecommons.org/licenses/by/4.0/legalcode
Credit "Chehili, Amine Kacem", link to the licence and say what you changed.
openstreetmap_odbl.zip is under the Open Database License 1.0 (see inside). Source data keep their providers' terms.
"""
CARD = """# {title}

Version {version}. Ten governorates: {governorates}. Grid: EPSG:32632, 250 m.
DOI: https://doi.org/{doi}

Cite as: Kacem, A. (2026). {title} (Version {version}) [Data set]. Zenodo. https://doi.org/{doi}

> Research data, not an official warning service. In case of fire, follow Civil Protection.

| File | Content |
|---|---|
| `fire_events.parquet`, `.csv` | {n_events} events seen by VIIRS Suomi-NPP, {first} to {last}; {n_forest} are forest fires from May to October. {n_heat} are probably industry or burning waste: leave out `steady_heat` |
| `detections.parquet` | The satellite detections behind each fire |
| `burn_scars_s2.gpkg`, `burn_severity_s2.zip` | {n_s2} burn scars at 20 m since 2016 ({ok_s2} without a warning) |
| `burn_scars_landsat.gpkg`, `burn_severity_landsat.zip` | {n_ls} burn scars at 30 m since 2013 ({ok_ls} without a warning) |
| `progression_fires.gpkg`, `progression_steps.csv` | {n_prog} large fires with the area seen at each satellite pass; {n_a} in tier A |
| `progression_detections.parquet` | The detections behind each pass: every VIIRS satellite (Suomi-NPP, NOAA-20, NOAA-21), Tunisia and Algeria |
| `fire_weather_daily.zip` | Daily noon weather and Fire Weather Index, about 9 km, {wx0} to {wx1} |
| `static_250m.tif` | Forest mask, terrain, land cover of 2011, population |
| `monthly_predictors_250m.zip` | {n_cubes} monthly rasters: weather, drought, vegetation (April to September) |
| `monthly_samples.parquet` | Training table of the monthly models |
| `reference_scores.zip` | Scores to beat, year by year |
| `openstreetmap_odbl.zip` | Distance to roads (ODbL licence) |

Every column is explained in `DICTIONARY.csv`. `SHA256SUMS.txt` checks the download.

## How to test a model fairly
- Predict each year from 2016 to 2025 with earlier years only. Keep 2026 for the very end.
- Monthly rasters describe the month BEFORE the fire month.
- Compare with fire history and with the Fire Weather Index, not only with chance (`reference_scores.zip`).

## Do not use it for
- Official statistics: small, short or cloud-covered fires are missing, and {n_single} of the fires in forest from May to October
  were detected only once and cannot be confirmed.
- The cause or the exact start point of a fire: a detection is precise to about 375 m and comes after the start.
- Scars with a warning in `flags`, without looking at them first.
- A trend in the number of fires without care: cloud and satellite gaps change from year to year.

## Known limits
- Near-real-time detections (`unchecked_type`) are not yet sorted by NASA into vegetation and other heat sources.
- `steady_heat` marks places that are hot on many nights. Factories seen less often, or also by day, are not marked.
  One site beside Menzel Bourguiba, the only one found in the forest mask, is removed.
- Scars follow the EFFIS outlines, so their agreement with EFFIS is not an independent check.
- Scars of fires after early October 2026 are provisional: the images after the fire are incomplete.
- The drought codes (DMC, DC) never restart: after several dry years in the south they reach values far above the usual scale.
- Cloud gaps in the monthly land temperature and vegetation layers are filled with the mean of nearby pixels (up to about 6 km for
  land temperature). The filled cells are not marked.
- The models behind `reference_scores.zip` fill a missing predictor with its median over their training years.
- Fire growth per pass is partly apparent: a pass that sees the fire from the swath edge has pixels up to about four times larger
  than at nadir, so the area seen jumps with no real growth. Compare passes with similar pixel sizes (`scan`, `track`).
- No field check has been done.

## Sources
NASA FIRMS (VIIRS); EFFIS, (c) European Union (burnt areas; outlines reused unchanged); modified Copernicus Sentinel-2 data; Landsat 8/9
(USGS); Cloud Score+ (Google); Copernicus DEM; ERA5-Land, generated using Copernicus Climate Change Service information;
CHIRPS v3 (UCSB); MODIS MOD11A1 and MOD13Q1 (NASA); GLC_FCS30D (CC BY 4.0); SRTM (NASA/USGS); WorldPop (CC BY 4.0); geoBoundaries
(CC BY 4.0); OpenStreetMap contributors (ODbL). Neither the European Commission nor ECMWF is responsible for any use of this data.

Licence: CC BY 4.0, credit "Chehili, Amine Kacem", DOI {doi} (`LICENSE.txt`).

## Français
Données ouvertes sur les feux de forêt dans dix gouvernorats tunisiens : feux détectés par satellite depuis 2012, cicatrices de
feu à 20-30 m avec sévérité, progression des grands feux, météo et indice feu météo quotidiens, et couches mensuelles à 250 m.
Données de recherche, sans vérification de terrain : ce n'est ni une statistique officielle ni un service d'alerte.

## العربية
بيانات مفتوحة حول حرائق الغابات في عشر ولايات تونسية: الحرائق المرصودة بالأقمار الصناعية منذ 2012، والمساحات المحترقة بدقة 20 إلى 30 مترا
مع درجة الضرر، وتطور الحرائق الكبرى، والطقس اليومي ومؤشر خطر الحريق، وطبقات شهرية بدقة 250 مترا.
هذه بيانات للبحث لم يتم التحقق منها ميدانيا، وليست إحصائيات رسمية ولا خدمة إنذار.
"""


def card(cfg: dict, ev, fires, scars: dict, days: pd.DatetimeIndex, cubes: list[str]) -> str:
    """Data card. Every count comes from the tables being published."""
    f = ev[ev["in_forest"] & ev["in_season"]]
    return CARD.format(
        title=cfg["title"], version=cfg["version"], doi=cfg["doi"],
        governorates=", ".join(sorted(ev["governorate"].unique())),
        n_events=len(ev), first=f"{ev['start_utc'].min():%Y-%m-%d}", last=f"{ev['start_utc'].max():%Y-%m-%d}",
        n_forest=len(f), n_heat=int(ev["steady_heat"].sum()), n_single=int((f["n_detections"] == 1).sum()), n_prog=len(fires),
        n_a=int((fires["tier"] == "A").sum()), n_s2=len(scars["s2"]), ok_s2=int((scars["s2"]["flags"].fillna("") == "").sum()),
        n_ls=len(scars["landsat"]), ok_ls=int((scars["landsat"]["flags"].fillna("") == "").sum()),
        wx0=f"{days[0]:%Y-%m-%d}", wx1=f"{days[-1]:%Y-%m-%d}", n_cubes=len(cubes))


def steady_heat(hot: pd.DataFrame, radius_m: float, min_days: int, min_night_share: float) -> set[int]:
    """Events with a detection (x, y in metres) at a place that is hot on many different days, nearly always at night."""
    from scipy.spatial import cKDTree

    xy = hot[["x", "y"]].to_numpy()
    day, night = hot["acq_datetime"].dt.strftime("%Y%m%d").to_numpy(), (hot["daynight"] == "N").to_numpy()
    near = cKDTree(xy).query_ball_point(xy, radius_m)
    hit = [len(i) >= min_days and night[i].mean() >= min_night_share and len(set(day[i])) >= min_days for i in near]
    return set(hot["event"][hit])


def fire_events(events: pd.DataFrame, gov: np.ndarray, names: dict[int, str], forest: np.ndarray, grid, season, heat=()):
    """Public table of the fires of the named governorates. `gov`, `forest`: rasters on `grid`."""
    ev = events[events["cell_id"] >= 0]
    r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
    ev = ev.assign(governorate=pd.Series(gov[r, c], index=ev.index).map(names), in_forest=forest[r, c])
    ev = ev[ev["governorate"].notna()].rename(columns={
        "start": "start_utc", "last_datetime": "last_utc", "n_hotspots": "n_detections", "frp_sum": "frp_sum_mw",
        "duration_h": "observed_hours", "any_type_missing": "unchecked_type"})
    ev = ev.assign(in_season=ev["month"].isin(season), steady_heat=ev["event"].isin(heat))[list(EVENTS)].sort_values("event")
    return gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["longitude"], ev["latitude"]), crs=4326)


def detections(hot: pd.DataFrame, events: pd.Series) -> pd.DataFrame:
    """Detections of the published fires."""
    d = hot[hot["event"].isin(events)].rename(
        columns={"acq_datetime": "time_utc", "frp": "frp_mw", "scan": "scan_km", "track": "track_km"})
    return d[list(DETECTIONS)].sort_values(["event", "time_utc"])


def progression_detections(dets: pd.DataFrame) -> pd.DataFrame:
    """Detections behind the fire-growth steps, every VIIRS satellite, Tunisia and Algeria."""
    d = dets.rename(columns={"acq_datetime": "time_utc", "frp": "frp_mw", "scan": "scan_km", "track": "track_km"})
    return d[list(PROGRESSION_DETECTIONS)].sort_values(["effis_id", "time_utc", "satellite"], ignore_index=True)


def weather_year(wx: dict, year: int) -> pd.DataFrame:
    """One row per land cell and day. Sea cells are left out, nothing is filled."""
    t = np.nonzero(wx["days"].year == year)[0]
    i, j = np.nonzero(np.isfinite(wx["t2m_c"][t[0]]))
    out = {"date": np.repeat(wx["days"][t].to_numpy(), len(i)), "latitude": np.tile(wx["lat"][i], len(t)),
           "longitude": np.tile(wx["lon"][j], len(t))}
    out |= {n: wx[n][t][:, i, j].ravel().astype("float32") for n in WEATHER if n not in out}
    return pd.DataFrame(out)


def pack(path: Path, files: dict[str, Path], private: list[str], compress: bool = False) -> None:
    """Zip `files` (name inside the archive -> source). Refuses private sources and missing files."""
    for src in files.values():
        if any(w in part for w in private for part in src.resolve().parts):
            raise ValueError(f"private source: {src}")
    if not files:
        raise ValueError(f"nothing to pack in {path.name}")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED) as z:
        for name, src in sorted(files.items()):
            z.write(src, name)


def dictionary(tables: dict[str, dict[str, str]]) -> pd.DataFrame:
    return pd.DataFrame([(t, c, d) for t, cols in tables.items() for c, d in cols.items()],
                        columns=["file", "column", "meaning"])


def checksums(folder: Path) -> str:
    """Lines `sha256  name` for every file except the list itself."""
    out = []
    for p in sorted(folder.iterdir()):
        if p.name != "SHA256SUMS.txt":
            with p.open("rb") as f:
                out.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {p.name}")
    return "\n".join(out) + "\n"
