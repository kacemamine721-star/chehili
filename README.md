# tn-wildfire

Monthly forest-fire susceptibility and fire-behaviour sensitivity for Northern Tunisia from open satellite
data (Google Earth Engine, NASA FIRMS, EFFIS, OpenStreetMap), with random forest, XGBoost, a neural network
and an eight-family benchmark. Adapts Choi, Yun & Chae (2025, *Land* 14:1155) to the forests of Jendouba,
Béja, Le Kef, Siliana and Bizerte using a homogeneous 2012-2026 VIIRS Suomi-NPP record, predictors from the
month before each fire, split-isolated non-fire sampling, full-forest population evaluation and 30-draw
Monte Carlo sensitivity analysis, plus Rothermel global sensitivity and EFFIS burnt-area validation.

Results are in `outputs/metrics/*.json`, `outputs/tables/` and the notebook; this README deliberately
quotes no numbers, so it can never disagree with them.

## Deliverables

| Item | Where |
|---|---|
| Report | `report/main.pdf` (unified scientific report) and `report/tutorial.pdf` (step-by-step tutorial) |
| Earth Engine script | `gee/project6_predictors.js` (Code Editor); the Python pipeline does the same through `earthengine-api` (`src/tn_wildfire/data/gee.py`) |
| Python notebook | `notebooks/project6.ipynb` (executed) |
| Risk maps, PNG | `outputs/figures/` (Fig. 1-6, class maps, PR curves, Monte Carlo sensitivity, Rothermel Sobol, EFFIS check) |
| Risk maps, GeoTIFF | `tn-wildfire export` writes `outputs/deliverables/maps_geotiff/` (season susceptibility and risk classes, EPSG:32632, 250 m) |
| Sample tables (CSV) and package versions | `outputs/deliverables/samples/`, `outputs/deliverables/requirements-frozen.txt` (also `uv.lock`) |

`outputs/deliverables/` is not tracked by git (data); it is rebuilt by `tn-wildfire export`.

## Run it (Docker only)

Prerequisites: Docker, an Earth Engine project (`earthengine authenticate` once on the host) and a free
[FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/map_key/).

```bash
cp .env.example .env          # fill in EE_PROJECT and FIRMS_MAP_KEY (never commit .env)
docker compose build
docker compose run --rm tnw --help
```

Main single-sensor 2012-2026 pipeline (`configs/model.yaml`, version `susceptibility`):

```bash
docker compose run --rm tnw static              # static predictors on the 250 m grid (Earth Engine)
docker compose run --rm tnw cube --start 2012-04 --end 2026-09
docker compose run --rm tnw burned --years 2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026 --product modis
docker compose run --rm tnw burned --years 2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026 --product viirs
docker compose run --rm tnw boundaries
docker compose run --rm tnw distances           # OSM roads, cropland, built-up
docker compose run --rm tnw firms-archive       # VIIRS S-NPP yearly country archive 2012-2025, no key
docker compose run --rm tnw firms               # 2026 VIIRS active fires (FIRMS area API)
docker compose run --rm tnw events
docker compose run --rm tnw climatology
docker compose run --rm tnw samples
docker compose run --rm tnw train               # RF, XGBoost, MLP + population test
docker compose run --rm tnw benchmark           # 8-family model comparison
docker compose run --rm tnw sensitivity-mc      # Monte Carlo sensitivity, frozen tests, 30 draws
docker compose run --rm tnw maps
docker compose run --rm tnw figures --map-year 2025
docker compose run --rm tnw figures --map-year 2026
docker compose run --rm tnw effis-burned        # EFFIS burnt areas, checked against VIIRS/MODIS
docker compose run --rm tnw fire-weather        # ERA5-Land at fire starts (Earth Engine)
docker compose run --rm tnw spread-gsa          # Rothermel Morris + Sobol sensitivity
docker compose run --rm tnw export
```

The initial 2020-2026 multi-sensor baseline stays reproducible with `-m model_baseline`
(`configs/model_baseline.yaml`):

```bash
docker compose run --rm tnw -m model_baseline events
docker compose run --rm tnw -m model_baseline samples
docker compose run --rm tnw -m model_baseline train
docker compose run --rm tnw -m model_baseline benchmark
docker compose run --rm tnw -m model_baseline sensitivity
```

Tests and notebook:

```bash
docker compose run --rm --entrypoint pytest tnw -q
docker compose --profile notebook up jupyter                                   # http://localhost:8888
```

Python 3.11 and every package are pinned in `uv.lock`; seed 42 everywhere. Two runs of `train` in the
container give the same metrics (to floating-point precision).

## Layout

| Path | Content |
|---|---|
| `configs/` | study area and grid (`region.yaml`), dataset IDs (`datasets.yaml`), main protocol (`model.yaml`), baseline (`model_baseline.yaml`), spread (`spread.yaml`) |
| `src/tn_wildfire/` | package: `data` (Earth Engine, FIRMS, EFFIS, OSM), `features` (sampling, panel, extraction, screening), `models`, `maps`, `spread`, `viz`, `cli.py` |
| `gee/` | Earth Engine Code Editor script |
| `notebooks/` | Project 6 notebook (thin layer over the package) |
| `tests/` | unit and end-to-end tests on synthetic fixtures |
| `outputs/` | generated results: metrics, tables, figures (maps and deliverables are not tracked) |
| `data/` | downloaded and intermediate data (not tracked) |

## Data sources

NASA FIRMS VIIRS 375 m active fires (S-NPP, NOAA-20, NOAA-21); EFFIS Rapid Damage Assessment & archive burnt
areas; ERA5-Land daily & hourly aggregates; CHIRPS v3; MODIS MOD11A1, MOD13Q1, MCD64A1; VIIRS VNP64A1; SRTM;
ESA WorldCover v200; WorldPop R2025A; geoBoundaries; OpenStreetMap (Geofabrik, ODbL). Exact identifiers are
in `configs/datasets.yaml`; each provider's licence applies to the data.
