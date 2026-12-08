<div align="center">

<img src="assets/brand/banner-github.png" alt="Chehili شهيلي: open fire data and models for Tunisian forests, with a map of the forests of ten governorates" width="100%" />

<p><strong>Chehili (شهيلي) is the hot Saharan wind that dries the forests of Tunisia and fans their fires.<br />This project records those fires, rates the danger of each day, and is building a model of how fire spreads.</strong></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-14211C?style=flat-square&logo=python&logoColor=EDBE45" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Runtime-Docker-14211C?style=flat-square&logo=docker&logoColor=EDBE45" alt="Docker" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-14211C?style=flat-square" alt="Code licence: MIT" /></a>
  <a href="LICENSE-CC-BY-4.0"><img src="https://img.shields.io/badge/Data-CC_BY_4.0-14211C?style=flat-square" alt="Data licence: CC BY 4.0" /></a>
  <img src="https://img.shields.io/badge/Status-Research-EDBE45?style=flat-square" alt="Status: research" />
</p>

<p><a href="#the-data">Data</a> · <a href="#daily-danger">Daily danger</a> · <a href="#roadmap">Roadmap</a> · <a href="#quick-start">Quick start</a> · <a href="#limits">Limits</a></p>

</div>

> [!IMPORTANT]
> Chehili is research. It is not an official warning service: in case of fire, follow Civil Protection (Protection civile, الحماية المدنية).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-fires-dark.png" />
  <img src="assets/brand/readme-fires-light.png" alt="Map of every forest fire detected by satellite from May to October, 2012 to 2026, in ten governorates, with a bar chart of fires per year" width="100%" />
</picture>

The goal is an open fire data set and an honest baseline that researchers, students, forest services and developers can use to protect Tunisian forests. A model is kept only if it beats two simple references: fire history and the Fire Weather Index.

## The data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-scars-dark.png" />
  <img src="assets/brand/readme-scars-light.png" alt="Burn severity of four fires drawn at the same scale: Le Kef 2021, Kasserine 2021, Siliana 2026 and Jendouba 2023" width="100%" />
</picture>

| | Layer | Detail | Source | Status |
|:-:|---|---|---|---|
| <img src="assets/brand/tiles/fire.svg" width="40" height="40" alt="" /> | **Forest fires** | One point per fire, since 2012 | VIIRS Suomi-NPP | Built |
| <img src="assets/brand/tiles/burned.svg" width="40" height="40" alt="" /> | **Burn scars** | 20 m since 2016, 30 m since 2013, with severity | Sentinel-2, Landsat 8/9 | First version, fires of 30 ha and more |
| <img src="assets/brand/tiles/spread.svg" width="40" height="40" alt="" /> | **Fire progressions** | Burning area at each satellite pass | VIIRS, EFFIS outlines | First version, large fires |
| <img src="assets/brand/tiles/temperature.svg" width="40" height="40" alt="" /> | **Daily fire weather** | About 9 km, since 2011, with the Fire Weather Index | ERA5-Land | Built |
| <img src="assets/brand/tiles/satellite.svg" width="40" height="40" alt="" /> | **Monthly predictors** | 250 m: vegetation, drought, heat, terrain, roads | MODIS, CHIRPS, SRTM, OpenStreetMap | Built |
| <img src="assets/brand/tiles/forest.svg" width="40" height="40" alt="" /> | **Vegetation and fuel map** | 10–20 m | Sentinel-1 and Sentinel-2 | Next |

Version 0.1 of the data set is packed (`chehili release`) but not published yet. The code below rebuilds the layers marked as built or first version from open sources.

**Ten governorates:** Jendouba, Béja, Le Kef, Siliana, Bizerte, Kasserine, Zaghouan, Kairouan, Nabeul and Ben Arous.

## Daily danger

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-danger-dark.png" />
  <img src="assets/brand/readme-danger-light.png" alt="Bar charts comparing the Fire Weather Index, fire history, a simple model and XGBoost. XGBoost finds the most fires among the places and days rated highest; the Fire Weather Index is best at choosing the day" width="100%" />
</picture>

Each forest square of 1 km gets a danger score for each day of the fire season.

- **Where and in which season:** XGBoost finds more fires than both references.
- **Which day of the month:** the plain Fire Weather Index is still the best.
- **Simple model:** fire history, forest area, Fire Weather Index and season.

The result numbers in the pictures are read from files written by the pipeline (`outputs/metrics/`, `outputs/tables/`), never typed by hand.

## Roadmap

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/pipeline-roadmap-dark.png" />
  <img src="assets/brand/pipeline-roadmap-light.png" alt="Five steps: open fire data (first layers), daily danger (first baseline), fire spread (in progress), own engine (research), platform (planned)" width="100%" />
</picture>

A preview of the platform replays a real fire of July 2026 in English, French and Arabic: open `assets/ui/replay.html` in a browser. The interface kit is `assets/ui/kit.html`.

## Quick start

You need Docker, an Earth Engine project (run `earthengine authenticate` once on your computer) and a free [FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/map_key/).

```bash
cp .env.example .env          # fill in EE_PROJECT and FIRMS_MAP_KEY (never commit .env)
docker compose build
docker compose run --rm chehili --help
```

<details>
<summary><strong>Build the ten-governorate data and the daily baseline</strong></summary>

```bash
run="docker compose run --rm chehili -m model_north10"
years=2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026

$run boundaries
$run static                                   # terrain, population
$run landcover                                # forest and land cover of 2011, before the first fire season
$run distances                                # roads, cropland, built-up
$run cube --start 2012-04 --end 2026-09       # monthly predictors
$run burned --years $years --product modis
$run burned --years $years --product viirs
$run firms-archive                            # fire detections 2012-2025, no key
$run firms                                    # fire detections 2026
$run events                                   # detections grouped into fires
$run climatology
$run samples
$run weather                                  # daily ERA5-Land weather
$run daily-danger                             # references, simple model, XGBoost
$run effis-burned                             # EFFIS outlines, checked against VIIRS and MODIS
$run progressions
$run burn-scars                               # Sentinel-2, 20 m
$run burn-scars --sensor landsat              # Landsat 8/9, 30 m
$run release                                  # public data set with data card and checksums
```

</details>

Tests and notebook:

```bash
docker compose run --rm --entrypoint pytest chehili -q
docker compose --profile notebook up jupyter          # http://localhost:8888
```

Dependencies are pinned in `uv.lock` and random seeds are fixed (42).

## Limits

- **Small fires are missed.** VIIRS sees a place a few times a day, so short or small fires can go unseen.
- **Some detections may not be forest fires.** One industrial site beside Menzel Bourguiba has been removed. Many small fires rest on a single detection and cannot be confirmed.
- **Danger scores use the weather of the day itself,** not a forecast. A real forecast will score lower.
- **Burn severity uses international classes,** not yet checked on the ground in cork oak or Aleppo pine. Scars with a known problem (clouds, few images, sensors that disagree) say so in the column `flags`.

## Course version

The project began as a course project (Advanced Geomatics, Project 6) on five governorates, under the name `tn-wildfire`. That version is the tag `v0.1-project6`. It adapts Choi, Yun & Chae (2025, *Land* 14:1155).

> [!WARNING]
> Its scores can look better than they should. The forest map dates from 2021, so forest that burned earlier can be missing. The monthly vegetation images can include the first days of the month being predicted, and the NDVI anomaly uses a 2003–2019 average. The ten-governorate version corrects these points.

<details>
<summary><strong>Figures of the course version</strong></summary>

#### 1. Study Domain & Multi-Sensor Burnt-Area Cross-Check

Five northern Tunisian forest governorates partitioned strictly in time (2012–2023 training, 2024–2025 held-out test, 2026 external validation), verified against historical EFFIS perimeters and independent MODIS/VIIRS burned-area layers (`MCD64A1`, `VNP64A1`).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="outputs/figures/fig1_study_area.png" alt="Study area across five northern Tunisian governorates with temporal fire splits" width="100%" />
      <br /><sub><strong>Study grid &amp; temporal splits:</strong> forested cells (tree + shrub mask) and VIIRS S-NPP ignition sample distribution.</sub>
    </td>
    <td width="50%" align="center">
      <img src="outputs/figures/susceptibility_effis_check.png" alt="EFFIS burnt area polygons checked against VIIRS S-NPP, MCD64A1, and VNP64A1" width="100%" />
      <br /><sub><strong>Independent EFFIS audit:</strong> multi-year EFFIS polygons cross-checked against VIIRS S-NPP and burned-area products by fire size class.</sub>
    </td>
  </tr>
</table>

#### 2. Ensemble Susceptibility Maps & External Season Validation

Spatial predictions aggregate monthly May–October predictors across the forest mask, pairing Random Forest, XGBoost, and MLP outputs with inter-model standard deviation and overlaying independent season MODIS burned-scar polygons.

<table>
  <tr>
    <td width="52%" align="center">
      <img src="outputs/figures/fig6_maps_2025.png" alt="2025 fire season mean monthly susceptibility across Random Forest, XGBoost, MLP, and model disagreement" width="100%" />
      <br /><sub><strong>2025 fire-season ensemble:</strong> mean monthly susceptibility across RF, XGBoost, and MLP alongside inter-model disagreement.</sub>
    </td>
    <td width="48%" align="center">
      <img src="outputs/figures/fig_classes_rf_2026.png" alt="2026 Random Forest risk classes overlaid with MODIS MCD64A1 season burned areas" width="100%" />
      <br /><sub><strong>2026 external risk classes:</strong> five-tier hazard zoning with observed season <code>MCD64A1</code> burned perimeters overlaid in blue.</sub>
    </td>
  </tr>
</table>

#### 3. Discrimination, Sampling Robustness & Physics Spread Sensitivity

Evaluation combines held-out case-control ROC curves (against weather-only and month-only baselines), 30-draw Monte Carlo ablations over buffer distances, control ratios, matching, LST, and predictor groups, and global Sobol variance decomposition of surface fire behavior.

<table>
  <tr>
    <td width="35%" align="center">
      <img src="outputs/figures/fig4_roc.png" alt="ROC curves with 95% bootstrap confidence intervals for Random Forest, XGBoost, MLP, and baselines" width="100%" />
      <br /><sub><strong>Held-out discrimination:</strong> ROC curves with bootstrap intervals and domain baselines.</sub>
    </td>
    <td width="65%" align="center">
      <img src="outputs/figures/susceptibility_sensitivity_mc.png" alt="Monte Carlo paired-difference sensitivity across buffer, ratio, matching, LST, and predictor groups" width="100%" />
      <br /><sub><strong>Monte Carlo sensitivity:</strong> paired metric shifts across sampling geometry, temporal matching, and feature groups.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="outputs/figures/spread_gsa_sobol.png" alt="Rothermel surface fire global sensitivity Sobol indices under Tunisian fire-day weather" width="88%" />
      <br /><sub><strong>Rothermel global sensitivity (Phase B preview):</strong> total (<code>ST</code>) and first-order (<code>S1</code>) Sobol indices for spread rate and flame length across representative fuel models under ERA5-Land fire-day conditions.</sub>
    </td>
  </tr>
</table>

</details>

<details>
<summary><strong>Commands of the course version</strong></summary>

Main single-sensor 2012–2026 pipeline (`configs/model.yaml`, version `susceptibility`):

```bash
docker compose run --rm chehili static              # static predictors on the 250 m grid (Earth Engine)
docker compose run --rm chehili cube --start 2012-04 --end 2026-09
docker compose run --rm chehili burned --years 2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026 --product modis
docker compose run --rm chehili burned --years 2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026 --product viirs
docker compose run --rm chehili boundaries
docker compose run --rm chehili distances           # OSM roads, cropland, built-up
docker compose run --rm chehili firms-archive       # VIIRS S-NPP yearly country archive 2012-2025, no key
docker compose run --rm chehili firms               # 2026 VIIRS active fires (FIRMS area API)
docker compose run --rm chehili events
docker compose run --rm chehili climatology
docker compose run --rm chehili samples
docker compose run --rm chehili train               # RF, XGBoost, MLP + population test
docker compose run --rm chehili benchmark           # 8-family model comparison
docker compose run --rm chehili sensitivity-mc      # Monte Carlo sensitivity, frozen tests, 30 draws
docker compose run --rm chehili forward             # every year 2016-2025 predicted from earlier years only
docker compose run --rm chehili maps
docker compose run --rm chehili figures --map-year 2025
docker compose run --rm chehili figures --map-year 2026
docker compose run --rm chehili effis-burned        # EFFIS burnt areas, checked against VIIRS/MODIS
docker compose run --rm chehili progressions        # past fires seen often enough by VIIRS to test spread
docker compose run --rm chehili fire-weather        # ERA5-Land at fire starts (Earth Engine)
docker compose run --rm chehili spread-gsa          # Rothermel Morris + Sobol sensitivity
docker compose run --rm chehili export
```

The initial 2020–2026 multi-sensor baseline stays reproducible with `-m model_baseline` (`configs/model_baseline.yaml`):

```bash
docker compose run --rm chehili -m model_baseline events
docker compose run --rm chehili -m model_baseline samples
docker compose run --rm chehili -m model_baseline train
docker compose run --rm chehili -m model_baseline benchmark
docker compose run --rm chehili -m model_baseline sensitivity
```

`chehili export` writes the GeoTIFF maps, sample tables and package versions to `outputs/deliverables/` (not tracked). The Earth Engine script is `gee/project6_predictors.js` and the notebook is `notebooks/project6.ipynb`.

</details>

## Repository

| Path | Content |
|---|---|
| `src/chehili/` | Python package: `data`, `features`, `models`, `danger`, `spread`, `maps`, `viz`, `cli.py` |
| `configs/` | Regions and grids, dataset IDs, models, daily danger, burn scars, spread |
| `outputs/` | Generated metrics, tables and figures |
| `assets/` | Logo, icons, map sprites, fonts, interface kit ([rules](assets/README.md)) |
| `tests/` | Tests on synthetic data |
| `gee/`, `notebooks/` | Earth Engine script and notebook of the course version |

## Licence and sources

© 2026 Amine Kacem. Chehili is free to use, study, change and share, also commercially.

| What | Licence |
|---|---|
| **Code:** `src/`, `tests/`, `configs/`, `gee/`, `notebooks/`, `assets/build/` and the interface code in `assets/ui/` | [MIT](LICENSE) |
| **Everything else:** data, maps, figures, results, texts, logo and icons | [CC BY 4.0](LICENSE-CC-BY-4.0): credit **“Chehili, Amine Kacem”**, link to the licence and say what you changed |

Not covered, because they belong to others:

- **Fonts:** Handjet and Rubik, SIL Open Font License 1.1.
- **Layers made from OpenStreetMap** (distance to roads): ODbL, © OpenStreetMap contributors.
- **Source data:** each provider's terms apply.

Sources: NASA FIRMS (VIIRS), EFFIS, ERA5-Land, CHIRPS v3, MODIS (MOD11A1, MOD13Q1, MCD64A1), VIIRS VNP64A1, Copernicus Sentinel-2, Cloud Score+, Landsat 8/9, GLC_FCS30D, ESA WorldCover, SRTM, WorldPop, geoBoundaries, OpenStreetMap. Dataset IDs are in `configs/`.
