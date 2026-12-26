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

from chehili.danger import daily as dd
from chehili.data import firms as fm
from chehili.data.gee import FILLED_BANDS

EVENTS = {
    "fire_id": "Stable name of the fire: UTC minute, latitude and longitude (3 decimals) of its first detection. Use it to compare versions. "
               "It changes only if the first detection changes (see the data card). Join it as text: made again from rounded coordinates, some differ.",
    "event": "Fire number, the same in `detections`. Can change between versions: use `fire_id`.",
    "start_utc": "First VIIRS detection (UTC). The fire started at that moment or before.",
    "last_utc": "Last detection (UTC). Not the end of the fire.",
    "longitude": "Centre of the strongest pixel of the first detection minute, WGS 84 (equal strength: the southernmost, then the "
                 "westernmost). Precision: `location_error_m`.",
    "latitude": "See longitude.",
    "scan_km": "Size of that pixel across the track (km).",
    "track_km": "Size of that pixel along the track (km).",
    "location_error_m": "Half the diagonal of that pixel (m): 500 x sqrt(scan_km^2 + track_km^2). If the heat was inside the pixel, it was at most this "
                        "far from the given point. Not included: the pointing error of the satellite, and the spread of the fire before it was seen, "
                        "so the ignition point can be farther.",
    "governorate": "Governorate of the 250 m cell.",
    "in_forest": "The cell is at least 20 % forest or shrub in the 2011 map. False: mostly farm fires.",
    "in_season": "May to October, the months used by the models.",
    "n_detections": "Number of detections. 1 = seen once, cannot be confirmed.",
    "frp_sum_mw": "Sum of the fire radiative power of the detections (MW).",
    "observed_hours": "Hours between the first and the last detection.",
    "unchecked_type": "At least one near-real-time detection, for which NASA gives no fire type yet.",
    "steady_heat": "True = the place is hot on many nights: probably industry or burning waste, not a vegetation fire. Leave it out.",
}
EVENTS_GEOMETRY = {"geometry": "Point of `longitude`, `latitude` (EPSG:4326), in the parquet file only. The .gpkg files are in EPSG:32632."}
DETECTIONS = {
    "fire_id": "Fire in `fire_events`.",
    "event": "Fire number in `fire_events`. Can change between versions: use `fire_id`.",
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
SEVERITY = {
    "dnbr": "Fall of the normalized burn ratio after the fire, `offset` already subtracted. Empty = no clear image.",
    "severity": "0 = not burned, 1 to 4 = low, moderate-low, moderate-high, high (limits in `burn_scars`). Empty = no clear image.",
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
    "pop_log": "log(1 + people per km2), WorldPop 2020: later than most fires, do not use it to predict them.",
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
    "spi3": "Rain of three months as a z-score against 1991-2020: that normal holds years later than the fires before 2021, so do not use it to predict them.",
    "rain_wet": "Rain from October to March (mm).",
    "lst_day": "Daytime surface temperature (degrees C, MODIS Terra).",
    "ndvi": "Vegetation index from images that end inside the month (MODIS Terra).",
    "ndvi_anom": "NDVI minus the mean of the 9 years before.",
    "nbr": "Normalized burn ratio from the same images.",
}
_FILLED = "had no clear image: 1 = filled with the mean of nearby pixels, 0 = observed, 255 = no value."
FILLED = {b: f"Whether `{b}` of `monthly_predictors_250m` {_FILLED}" for b in FILLED_BANDS}
_ANSWER = "Known only after the fire: never a predictor."
SAMPLES = {
    "cell_id": "Cell of the 250 m grid: row x 1068 + column, rows from the north, both from 0.",
    "year": "Year of the fire month.",
    "month": "Fire month.",
    "event": f"Fire number, empty without fire. {_ANSWER}",
    "start": f"First detection (UTC), empty without fire. {_ANSWER}",
    "n_hotspots": f"Number of detections, empty without fire. {_ANSWER}",
    "label": "1 = fire, 0 = no fire.",
    "pred_year": "Year of the monthly predictors.",
    "pred_month": "Month of the predictors: the month before the fire month.",
}
_DAY = "on `date`"
_NOON = "at 11 UTC (noon in Tunisia) on `date`"
# Same names as the models.
DAILY_PREDICTORS = {
    "doy": "Day of the year of `date`.",
    "log_history": f"log({dd.HISTORY_FLOOR} + past fires per year around the block, Gaussian kernel of 5 km). Fires of the years BEFORE the year of "
                   "`date` only. Empty in 2012, which has no year before it.",
    "log_forest": "log(number of 250 m forest cells in the block, 1 to 16). Map of 2011.",
    "t2m_c": f"Air temperature {_NOON} (degrees C).",
    "rh_pct": f"Relative humidity {_NOON} (%).",
    "wind_kmh": f"Wind speed {_NOON} (km/h).",
    "wind_max_kmh": f"Strongest hourly wind between 10 and 17 UTC {_DAY} (km/h): partly after the fire was seen.",
    "u10": f"Wind towards the east {_NOON} (m/s).",
    "v10": f"Wind towards the north {_NOON} (m/s).",
    "rain24_mm": f"Rain of the 24 hours before 11 UTC {_DAY} (mm).",
    "swvl1": f"Water in the top 7 cm of soil {_NOON} (m3/m3).",
    "ffmc": f"Fine Fuel Moisture Code {_DAY}.",
    "dmc": f"Duff Moisture Code {_DAY}.",
    "dc": f"Drought Code {_DAY}.",
    "isi": f"Initial Spread Index {_DAY}.",
    "bui": f"Buildup Index {_DAY}.",
    "fwi": f"Fire Weather Index {_DAY}.",
    "fwi_7d": "Mean Fire Weather Index of the 7 days that end on `date`.",
    "rain_30d": "Rain of the 30 days that end on `date` (mm).",
    "t2m_7d": "Mean noon temperature of the 7 days that end on `date` (degrees C).",
    "elevation": "Metres (SRTM, 2000).",
    "slope": "Degrees (SRTM, 2000).",
    "northness": "Cosine of the aspect (SRTM, 2000).",
    "eastness": "Sine of the aspect (SRTM, 2000).",
    "tpi": "Elevation minus the mean within 1 km (m; SRTM, 2000).",
    "frac_tree": "Share of trees, map of 2011.",
    "frac_shrub": "Share of shrub, map of 2011.",
    "frac_crop": "Share of crops, map of 2011.",
    "frac_built": "Share of built-up land, map of 2011.",
    "ndvi": "Vegetation index of the month BEFORE the month of `date`, from images that end inside it. Cloud gaps are filled.",
    "ndvi_anom": "The same NDVI minus the mean of the 9 years before it.",
    "nbr": "Normalized burn ratio from the same images as `ndvi`.",
}
_DAILY_PLACE = {
    "block_id": "1 km block of 4 x 4 cells of the 250 m grid: (row // 4) x 267 + column // 4, rows from the north, both from 0.",
    "longitude": "Centre of the block, WGS 84.",
    "latitude": "Centre of the block, WGS 84.",
    "date": "Day (UTC). A fire first seen before 06 UTC belongs to the day before.",
}
DAILY = _DAILY_PLACE | {
    "label": "1 = at least one forest fire was first seen in the block on that day, 0 = none.",
    "weight": "Number of block-days the row stands for: 1 for a fire, 1 / (share drawn) for a day without fire.",
    "n_detections": f"Detections of the largest fire that started there that day, empty without fire. 5 or more = a big fire in the scores. {_ANSWER}",
} | DAILY_PREDICTORS
DAILY_MONTHS = _DAILY_PLACE | {
    "fire_no": "Number of the fire day inside this file. Each number holds one fire day and the other days of its month at the same block.",
    "is_fire": "True = the day of the fire.",
} | DAILY_PREDICTORS
BLIND = {
    "first_day": "First day (UTC) without any Suomi-NPP data, industry included.",
    "last_day": "Last such day. No fire in `fire_events` on these days means unknown, not zero.",
}
SENTINEL3 = {
    "first_utc": "First Sentinel-3 fire pixel of the group (UTC). Groups: pixels within 2 km and 2 days, in the forest mask, May to October.",
    "last_utc": "Last Sentinel-3 fire pixel of the group (UTC).",
    "longitude": "Mean longitude of its 1 km pixels (degrees, WGS84).",
    "latitude": "Mean latitude of its 1 km pixels (degrees, WGS84).",
    "n_pixels": "Number of Sentinel-3 fire pixels (1 km), all passes together.",
    "frp_max_mw": "Highest fire radiative power of one pixel (MW, mid-infrared).",
    "seen_by_noaa20": "True if NOAA-20 has a detection within 2 km and 1 day.",
    "other_fire_near": "True if VIIRS has a detection within 3 km in the 60 days before or after: the trace may belong to that fire.",
    "burnt_ha": "Newly burnt ground on Sentinel-2 within 1 km of the pixels, 30 days after against 30 days before (ha).",
    "burn_trace": "True if `burnt_ha` is above 95 % of random forest places on the same dates. False does not prove a false alarm.",
}
SCORES = {
    "variant": "full = the model as described in `baseline.py` (daily) or in the README (monthly). no_satellite_vegetation = without `ndvi`, `ndvi_anom`, `nbr`.",
    "scorer": "Model or simple reference. Daily ones: see `baseline.py`.",
    "metric": "roc_auc: weighted AUC over the season. capture_top1, top5, top10: share of the fires in the 1, 5 or 10 % of places and days (or months) with the "
              "highest danger. Daily where_auc: AUC among the blocks of the same day. Daily when_auc: share of the other days of the month, same block, with a "
              "lower danger than the fire day. _big: fires with 5 detections or more only. Monthly within_month_auc: AUC among the cells of the same month.",
    "test_year, n_fire, n_big, value": "Yearly files: year predicted from the earlier years, its fires, its big fires, the score.",
    "mean, worst_year, best_year": "Summary files: mean over the years weighted by fires, lowest and highest year.",
    "lo, hi": "95 % interval of the mean: years drawn again at random.",
    "vs_<name>, _lo, _hi": "Score minus the score of <name> in the same years, with its 95 % interval. vs_full_model: this variant minus the full model.",
    "entrant, minus, years, fires": "daily_complex_models.csv: complex models on the rows of `daily_samples`. tabicl: TabICLv2. gru, gru_pre: recurrent network on 30 days, without and with "
                                    "Mediterranean pretraining. unet: small U-Net on daily maps. embed: `blend` with satellite embeddings of the year before. xgb_30d: XGBoost with the 30 days. "
                                    "additive_map: `additive` with a smooth map. minus: the model it is compared with. years, fires: test years and their fires.",
    "capture_top5, reference, difference": "daily_complex_models.csv: capture_top5 of the entrant, of the reference model, and the first minus the second.",
    "years_, weeks_, squares_ (_lo, _hi)": "95 % interval of the difference when years, 7-day weeks or 25 km squares are drawn again. _corrected: 99.3 %, because seven models were tried.",
    "when_auc_difference, _lo, _hi": "The same for when_auc, years drawn again.",
    "answer": "better, worse, as good as (within 3 points) or not settled, by a rule written before the test.",
    "largest_gain_not_excluded": "Largest upper end of the three 95 % intervals: a gain up to this size stays possible.",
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
| `blind_days.csv` | Periods of 4 days or more, May to October, when the satellite gave no data: a day without fire there is unknown |
| `sentinel3_only.csv` | Possible forest fires of 2020 to 2025 seen by Sentinel-3 and absent from `fire_events`; not confirmed |
| `detections.parquet` | The satellite detections behind each fire |
| `burn_scars_s2.gpkg`, `burn_severity_s2.zip` | {n_s2} burn scars at 20 m since 2016 ({ok_s2} without a warning) |
| `burn_scars_landsat.gpkg`, `burn_severity_landsat.zip` | {n_ls} burn scars at 30 m since 2013 ({ok_ls} without a warning) |
| `progression_fires.gpkg`, `progression_steps.csv` | {n_prog} large fires with the area seen at each satellite pass; {n_a} in tier A |
| `progression_detections.parquet` | The detections behind each pass: every VIIRS satellite (Suomi-NPP, NOAA-20, NOAA-21), Tunisia and Algeria |
| `fire_weather_daily.zip` | Daily noon weather and Fire Weather Index, about 9 km, {wx0} to {wx1} |
| `static_250m.tif` | Forest mask, terrain, land cover of 2011, population |
| `monthly_predictors_250m.zip` | {n_cubes} monthly rasters: weather, drought, vegetation (April to September) |
| `filled_cells_250m.zip` | For each of those months: which cells of land temperature and vegetation had no clear image and were filled |
| `monthly_samples.parquet` | Training table of the monthly models |
| `daily_samples.parquet` | Training table of the daily models, 1 km forest blocks, May to October: {n_daily_fire} block-days with a fire and a weighted random sample of {n_daily_none} without ({daily0} to {daily1}) |
| `daily_fire_months.parquet` | For each of those fire days, the other days of the month at the same block: is the right DAY picked? |
| `reference_scores.zip` | Scores to beat, year by year |
| `baseline.py`, `baseline.json` | Gives back the daily scores from these files: every model, every score, every setting |
| `openstreetmap_odbl.zip` | Distance to roads (ODbL licence) |

Every column is explained in `DICTIONARY.csv`. `SHA256SUMS.txt` checks the download.

## How to test a model fairly
- Predict each year from 2016 to 2025 with earlier years only. Keep 2026 for the very end.
- Our own scores of 2024 and 2025 are not blind: some choices were made after looking at them. We scored 2026 once.
- Monthly rasters describe the month BEFORE the fire month.
- Compare with fire history, with the Fire Weather Index and with the two combined (`climatology_x_fwi`, `additive` in `daily.csv`),
  not only with chance (`reference_scores.zip`).

- More complex models were tried on the same rows (`daily_complex_models.csv` in the same file). None is shown to be better than `blend`; most are not settled.

## How to repeat the daily baseline
- Run `python baseline.py` in this folder. It fits each model on the years before the test year and compares its scores with `reference_scores.zip`.
  It is also the exact definition of each model and each score.
- 2012 only gives the fire history. `weight` is for the scores, not for the fit.
- The weather is the one observed on the day itself, not a forecast, so a real warning may score lower.
- The rows of 2026 are included, but we already scored 2026 once with our models: use it at the very end, never to choose or tune.
- The models of version 0.1 also used population (2020) and distance to roads (2026), two maps later than most fires. That was a mistake: they are removed,
  and the scores in `reference_scores.zip` are new. Do not use `pop_log` or `dist_road_m` to predict earlier fires.

## Fire names
- `fire_id` is made from the first detection of the fire only. The order of the table and the other fires never change it.
- It still changes when the first detection changes: a new version adds an earlier detection within 1 km and 2 days, removes the first one, or NASA's
  final processing moves its time or place. Fires with `unchecked_type` are the most exposed. When two fires become one, the earlier name stays.
- `event` is a row number kept for this version only.

## Do not use it for
- Official statistics: small, short or cloud-covered fires are missing, and {n_single} of the fires in forest from May to October
  were detected only once and cannot be confirmed. The forest service counts several times more fires each year than the satellites see, and
  that ratio changes from year to year.
- The cause, the exact start point or the start time of a fire: the pixel centre is known to `location_error_m`, the fire may have
  started farther away, and a detection comes after the start. The last
  satellite pass that saw no fire is not given: the times of the passes without a detection, and their clouds, are not in our data.
- Scars with a warning in `flags`, without looking at them first.
- Proof that nothing burned: a fire absent from the list may have happened. Sentinel-3 reports many small, short fires that this list does not hold.
  {s3_share} of those that no VIIRS satellite saw left newly burnt ground on Sentinel-2 (only where no other fire was near), against 5 % of random
  places: some are real, the others are not settled. Never add them to `fire_events` to count fires per year: Sentinel-3 covers only part of the years.
- A trend in the number of fires without care: clouds change from year to year, and Suomi-NPP was blind for several weeks in 2022, 2024 and 2026
  (`blind_days.csv`). Version 0.1 did not say it, and its daily models counted these days as days without fire.

## Known limits
- Near-real-time detections (`unchecked_type`) are not yet sorted by NASA into vegetation and other heat sources.
- `steady_heat` marks places that are hot on many nights. Factories seen less often, or also by day, are not marked.
  One site beside Menzel Bourguiba, the only one found in the forest mask, is removed.
- Scars follow the EFFIS outlines, so their agreement with EFFIS is not an independent check.
- Scars of fires after early October 2026 are provisional: the images after the fire are incomplete.
- The drought codes (DMC, DC) never restart: after several dry years in the south they reach values far above the usual scale.
- Cloud gaps in the monthly land temperature and vegetation layers are filled with the mean of nearby pixels (up to about 6 km for
  land temperature). `filled_cells_250m.zip` marks them. In the forest they are rare, and for land temperature they are almost the same cells
  every month (mostly sea and coast), so few of them are clouds. Along the coast, the ERA5-Land and CHIRPS layers are filled in the same way, without a mark.
- The models behind `reference_scores.zip` fill a missing predictor with its median over their training years.
- Fire growth per pass is partly apparent: a pass that sees the fire from the swath edge has pixels up to about four times larger
  than at nadir, so the area seen jumps with no real growth. Compare passes with similar pixel sizes (`scan`, `track`).
- No field check has been done.

## Sources
NASA FIRMS (VIIRS); EFFIS, (c) European Union (burnt areas; outlines reused unchanged); modified Copernicus Sentinel-2 and Sentinel-3 data (fire pixels: DOI 10.24381/cds.95afd6ae); Landsat 8/9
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


def card(cfg: dict, ev, fires, scars: dict, days: pd.DatetimeIndex, cubes: list[str], daily: pd.DataFrame,
         s3: pd.DataFrame) -> str:
    """Data card. Every count comes from the tables being published."""
    f = ev[ev["in_forest"] & ev["in_season"]]
    alone = s3[~s3["seen_by_noaa20"] & ~s3["other_fire_near"]]
    return CARD.format(
        s3_share=f"{100 * alone['burn_trace'].mean():.0f} %",
        title=cfg["title"], version=cfg["version"], doi=cfg["doi"],
        governorates=", ".join(sorted(ev["governorate"].unique())),
        n_events=len(ev), first=f"{ev['start_utc'].min():%Y-%m-%d}", last=f"{ev['start_utc'].max():%Y-%m-%d}",
        n_forest=len(f), n_heat=int(ev["steady_heat"].sum()), n_single=int((f["n_detections"] == 1).sum()), n_prog=len(fires),
        n_a=int((fires["tier"] == "A").sum()), n_s2=len(scars["s2"]), ok_s2=int((scars["s2"]["flags"].fillna("") == "").sum()),
        n_ls=len(scars["landsat"]), ok_ls=int((scars["landsat"]["flags"].fillna("") == "").sum()),
        wx0=f"{days[0]:%Y-%m-%d}", wx1=f"{days[-1]:%Y-%m-%d}", n_cubes=len(cubes),
        n_daily_fire=int((daily["label"] == 1).sum()), n_daily_none=int((daily["label"] == 0).sum()),
        daily0=daily["date"].min().year, daily1=daily["date"].max().year)


def steady_heat(hot: pd.DataFrame, radius_m: float, min_days: int, min_night_share: float) -> set[int]:
    """Events with a detection (x, y in metres) at a place that is hot on many different days, nearly always at night."""
    from scipy.spatial import cKDTree

    xy = hot[["x", "y"]].to_numpy()
    day, night = hot["acq_datetime"].dt.strftime("%Y%m%d").to_numpy(), (hot["daynight"] == "N").to_numpy()
    near = cKDTree(xy).query_ball_point(xy, radius_m)
    hit = [len(i) >= min_days and night[i].mean() >= min_night_share and len(set(day[i])) >= min_days for i in near]
    return set(hot["event"][hit])


def first_pixels(events: pd.DataFrame, hot: pd.DataFrame) -> pd.DataFrame:
    """Events with the size of the pixel they are placed at (`scan_km`, `track_km`). Stops if that pixel is not in `hot`."""
    key = ["event", "acq_datetime", "latitude", "longitude"]
    px = hot[[*key, "scan", "track"]].rename(columns={"acq_datetime": "start", "scan": "scan_km", "track": "track_km"})
    out = events.merge(px, on=["event", "start", "latitude", "longitude"], how="left", validate="one_to_one")
    if out[["scan_km", "track_km"]].isna().any(axis=None):
        raise ValueError("fires without their first detection: run `events` again")
    return out


def location_error_m(scan_km, track_km):
    """Distance (m) from the centre of a pixel to its corner: half its diagonal, whatever the direction of the track."""
    return 500 * np.hypot(scan_km, track_km)


def fire_events(events: pd.DataFrame, gov: np.ndarray, names: dict[int, str], forest: np.ndarray, grid, season, heat=()):
    """Public table of the fires of the named governorates, from `first_pixels`. `gov`, `forest`: rasters on `grid`."""
    ev = events[events["cell_id"] >= 0]
    r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
    ev = ev.assign(governorate=pd.Series(gov[r, c], index=ev.index).map(names), in_forest=forest[r, c])
    ev = ev[ev["governorate"].notna()].rename(columns={
        "start": "start_utc", "last_datetime": "last_utc", "n_hotspots": "n_detections", "frp_sum": "frp_sum_mw",
        "duration_h": "observed_hours", "any_type_missing": "unchecked_type"})
    ev = ev.assign(fire_id=fm.fire_ids(ev["start_utc"], ev["latitude"], ev["longitude"]),
                   location_error_m=location_error_m(ev["scan_km"], ev["track_km"]).round().astype(int),
                   in_season=ev["month"].isin(season), steady_heat=ev["event"].isin(heat))[list(EVENTS)].sort_values("event")
    return gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev["longitude"], ev["latitude"]), crs=4326)


def detections(hot: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Detections of the published fires (`events`: the table of `fire_events`)."""
    d = hot.assign(fire_id=hot["event"].map(events.set_index("event")["fire_id"])).dropna(subset="fire_id").rename(
        columns={"acq_datetime": "time_utc", "frp": "frp_mw", "scan": "scan_km", "track": "track_km"})
    return d[list(DETECTIONS)].sort_values(["event", "time_utc"])


def progression_detections(dets: pd.DataFrame) -> pd.DataFrame:
    """Detections behind the fire-growth steps, every VIIRS satellite, Tunisia and Algeria."""
    d = dets.rename(columns={"acq_datetime": "time_utc", "frp": "frp_mw", "scan": "scan_km", "track": "track_km"})
    return d[list(PROGRESSION_DETECTIONS)].sort_values(["effis_id", "time_utc", "satellite"], ignore_index=True)


def daily_tables(s: dd.Samples, blocks: dd.Blocks, days: pd.DatetimeIndex, grid) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(`daily_samples`, `daily_fire_months`): the rows of the daily models, in their order. Nothing is filled."""
    code = np.flatnonzero(blocks.index.ravel() >= 0)  # block number on the grid, not its position among the forest blocks
    lon, lat = grid.to_lonlat(*blocks.xy.T)
    exact = ("doy", "log_history", "log_forest")  # the others are float32 inside the models too, or in XGBoost

    def table(d: pd.DataFrame, columns) -> pd.DataFrame:
        b = d["block"].to_numpy()
        d = d.assign(block_id=code[b], longitude=lon[b].round(5), latitude=lat[b].round(5), date=days[d["day"]])
        return d[list(columns)].astype({c: "float32" for c in DAILY_PREDICTORS if c not in exact})

    fire = s.rows["label"] == 1
    if not np.array_equal(s.rows.loc[fire, ["block", "day"]], s.fires[["block", "day"]]):
        raise ValueError("the fire rows are not in the order of the fires")
    n = pd.Series(pd.NA, s.rows.index, dtype="Int32")
    n[fire] = s.fires["n_hotspots"].to_numpy()
    rows = table(s.rows.assign(weight=s.rows["w"], n_detections=n), DAILY)
    empty = rows[[c for c in DAILY_PREDICTORS if c != "log_history"]].isna().sum()
    if empty.any():
        raise ValueError(f"empty predictors: {empty[empty > 0].to_dict()}")
    return rows, table(s.months.rename(columns={"group": "fire_no"}), DAILY_MONTHS)


def baseline_settings(cfg: dict, season: list[int]) -> dict:
    """Settings of `baseline.py`, from configs/danger.yaml, so that no number is typed twice."""
    return {
        "season_months": list(season), "first_test_year": cfg["first_test_year"], "big_fire_detections": cfg["big_fire_hotspots"],
        "seed": cfg["seed"], "xgb": cfg["xgb"], "xgb_columns": ["doy", "log_forest", *dd.WEATHER, *dd.STATIC, *dd.MONTHLY, "log_history"],
    }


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
