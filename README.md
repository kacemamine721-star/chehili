<div align="center">

<img src="assets/brand/banner-github.png" alt="Chehili الشهيلي, open wildfire modelling for northern Tunisia, with a map of the forests of the five study governorates" width="100%" />

<p>
  <strong>Chehili (الشهيلي) is the hot Saharan wind that dries the forests of northern Tunisia and fans their fires.<br />This project maps where those forests are likely to burn and is building a model of how the fire spreads.</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-14211C?style=flat-square&logo=python&logoColor=EDBE45" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Runtime-Docker_Only-14211C?style=flat-square&logo=docker&logoColor=EDBE45" alt="Docker Only" />
  <img src="https://img.shields.io/badge/Grid-EPSG%3A32632_%C2%B7_250m-14211C?style=flat-square" alt="EPSG:32632 250m" />
  <img src="https://img.shields.io/badge/Seed-42_Reproducible-14211C?style=flat-square" alt="Seed 42" />
</p>

</div>

---

Monthly forest-fire susceptibility and fire-behaviour sensitivity for Northern Tunisia from open satellite data (Google Earth Engine, NASA FIRMS, EFFIS, OpenStreetMap), with Random Forest, XGBoost, a neural network, and an eight-family benchmark. Adapts Choi, Yun & Chae (2025, *Land* 14:1155) to the forests of Jendouba, Béja, Le Kef, Siliana, and Bizerte using a homogeneous 2012–2026 VIIRS Suomi-NPP record, predictors from the month before each fire, split-isolated non-fire sampling, full-forest population evaluation, and 30-draw Monte Carlo sensitivity analysis, alongside Rothermel global sensitivity and EFFIS burnt-area cross-checks.

The aim is an open fire data set and an honest baseline for Tunisia that researchers, forest services and developers can build on. Every model is compared with two simple references, fire history and the Fire Weather Index, and is kept only if it does better.

> **Metric integrity policy:** All quantitative metrics live solely in `outputs/metrics/*.json`, `outputs/tables/`, and the executed notebook. This README deliberately quotes no numbers so prose can never disagree with generated artifacts.

---

## Roadmap

<div align="center">
  <img src="assets/brand/pipeline-roadmap.png" alt="Four steps: monthly susceptibility (working), fire spread (in progress), own engine (research), platform (planned)" width="100%" />
</div>

| Phase | Scope | Core Components | Status |
|---|---|---|---|
| **A · Susceptibility Grid** | 250 m static + monthly seasonal hazard (`EPSG:32632`) | VIIRS S-NPP homogenization, split-isolated controls, RF / XGBoost / MLP + 8-family benchmark, population test, 30-draw MC sensitivity | **Implemented** |
| **B · Fire Spread & Benchmark** | Surface fire physics & historical progression dataset | Rothermel / Balbi ROS, Scott & Burgan 40 fuel crosswalk, Morris & Sobol GSA, ForeFire coupling, Tunisian progression benchmark | **In progress** (Rothermel sensitivity and observed progressions done) |
| **C · Differentiable Engine** | Adjoint / gradient-based spread calibration | JAX cellular-automata / PDE spread solver, inverse wind & fuel-moisture fitting against VIIRS/MODIS active fronts | **Research** |
| **D · Operational Platform** | Forecast services & interactive situational awareness | PostGIS + STAC rasters, FastAPI hazard/spread API, MapLibre / deck.gl operational dashboard | **Planned** |

---

## Known Issues of the Published Five-Governorate Version

- The forest mask comes from a 2021 land-cover map. Forest that burned before 2021 can appear there as grass, so some earlier fires are missing.
- The monthly NDVI and NBR can include images from the first days of the month being predicted, and the NDVI anomaly uses a 2003–2019 average. Both can make scores look better than they are.

The ten-governorate version (`-m model_north10`) corrects these points.

## Visual Showcase

### 1. Study Domain & Multi-Sensor Burnt-Area Cross-Check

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

### 2. Ensemble Susceptibility Maps & External Season Validation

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

### 3. Discrimination, Sampling Robustness & Physics Spread Sensitivity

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

---

## Deliverables

| Item | Where |
|---|---|
| Earth Engine script | `gee/project6_predictors.js` (Code Editor); the Python pipeline runs the equivalent workflow via `earthengine-api` (`src/chehili/data/gee.py`) |
| Python notebook | `notebooks/project6.ipynb` (executed thin layer over `chehili`) |
| Risk & sensitivity figures (PNG) | `outputs/figures/` (study area, correlation, confusion matrix, ROC/PR curves, importance, 2025/2026 hazard maps, Monte Carlo sensitivity, Rothermel Sobol, EFFIS audit) |
| Risk maps (GeoTIFF) | `chehili export` writes `outputs/deliverables/maps_geotiff/` (season susceptibility and risk classes, `EPSG:32632`, `250 m`) |
| Sample tables & environment lock | `outputs/deliverables/samples/`, `outputs/deliverables/requirements-frozen.txt` (and `uv.lock`) |
| Brand and interface kit | `assets/` (logo, icons, map sprites, fonts, tokens); open `assets/ui/kit.html` and `assets/ui/replay.html` in a browser |

`outputs/deliverables/` is not tracked by git; rebuild it anytime with `chehili export`.

---

## Quick Start (Docker Only)

Prerequisites: Docker, an Earth Engine project (`earthengine authenticate` once on the host), and a free [FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/map_key/).

```bash
cp .env.example .env          # fill in EE_PROJECT and FIRMS_MAP_KEY (never commit .env)
docker compose build
docker compose run --rm chehili --help
```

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

Tests and Jupyter notebook:

```bash
docker compose run --rm --entrypoint pytest chehili -q
docker compose --profile notebook up jupyter                                   # http://localhost:8888
```

Python 3.11 and every dependency are pinned in `uv.lock`; global seed `42` enforces deterministic metrics across runs.

---

## Repository Layout

| Path | Content |
|---|---|
| `assets/` | Logo, icons, map sprites, fonts, design tokens, interface kit and fire replay preview (`assets/README.md`) |
| `configs/` | Study area and grid (`region.yaml`), dataset IDs (`datasets.yaml`), main protocol (`model.yaml`), baseline (`model_baseline.yaml`), spread (`spread.yaml`) |
| `src/chehili/` | Python package: `data` (Earth Engine, FIRMS, EFFIS, OSM), `features` (sampling, panel, extraction, screening), `models`, `maps`, `spread`, `viz`, `cli.py` |
| `gee/` | Earth Engine Code Editor predictor script |
| `notebooks/` | Executed notebook (thin orchestration over the package) |
| `tests/` | Unit and end-to-end tests on synthetic fixtures |
| `outputs/` | Generated metrics, tables, and figures (`maps/` and `deliverables/` are not tracked) |
| `data/` | Downloaded and intermediate rasters/tables (not tracked) |

---

## Data Sources

NASA FIRMS VIIRS 375 m active fires (S-NPP, NOAA-20, NOAA-21); EFFIS Rapid Damage Assessment & archive burnt areas; ERA5-Land daily & hourly aggregates; CHIRPS v3; MODIS MOD11A1, MOD13Q1, MCD64A1; VIIRS VNP64A1; SRTM; ESA WorldCover v200; WorldPop R2025A; geoBoundaries; OpenStreetMap (Geofabrik, ODbL). Exact dataset identifiers are listed in `configs/datasets.yaml`; each provider's licence applies to its data.

Fonts in `assets/fonts/`: Handjet and Rubik, SIL Open Font License 1.1.

This repository was called `tn-wildfire` until December 2026. The course version (Advanced Geomatics, Project 6) is the tag `v0.1-project6`.
