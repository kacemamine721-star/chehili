# tn-wildfire

Monthly forest-fire susceptibility for Northern Tunisia from open satellite data (Google Earth Engine, NASA
FIRMS, OpenStreetMap), with random forest, XGBoost and a neural network. The first module is the
Advanced Geomatics **Project 6** (INGE2, Manouba School of Engineering): the method of Choi, Yun & Chae
(2025, *Land* 14:1155) adapted to the forests of Jendouba, Béja, Le Kef, Siliana and Bizerte, with
predictors from the month before each fire, training on 2020-2023 and testing on 2024-2025 (plus 2026 as an
unseen season). Fire-spread simulation comes next.

Results are in `outputs/metrics/*.json`, `outputs/tables/` and the notebook; this README deliberately
quotes no numbers, so it can never disagree with them.

## Project 6 deliverables

| Brief item | Where |
|---|---|
| Report (10-15 pages) | submitted separately (not in this repository) |
| Earth Engine script | `gee/project6_predictors.js` (Code Editor); the Python pipeline does the same through `earthengine-api` (`src/tn_wildfire/data/gee.py`) |
| Python notebook | `notebooks/project6.ipynb` (executed) |
| Risk maps, PNG | `outputs/figures/` (Fig. 1-6, class maps, PR curves, sensitivity) |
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

Pipeline, in order (each step writes under `data/` or `outputs/`):

```bash
docker compose run --rm tnw static              # static predictors on the 250 m grid (Earth Engine)
docker compose run --rm tnw cube                # monthly predictors, Apr-Sep 2020-2026 (inputs for May-Oct fires)
docker compose run --rm tnw burned --product modis
docker compose run --rm tnw burned --product viirs
docker compose run --rm tnw boundaries
docker compose run --rm tnw distances           # OSM roads, cropland, built-up
docker compose run --rm tnw climatology         # 2020-2023 averages (question 4)
docker compose run --rm tnw firms               # VIIRS active fires (FIRMS area API)
docker compose run --rm tnw events
docker compose run --rm tnw samples
docker compose run --rm tnw train               # RF, XGBoost, MLP: baseline + tuned, all extensions
docker compose run --rm tnw benchmark
docker compose run --rm tnw sensitivity         # buffer, ratio, LST
docker compose run --rm tnw maps
docker compose run --rm tnw figures --map-year 2025
docker compose run --rm tnw export
```

Model v2 (2012-2026, one sensor, corrected sampling; `configs/model_v2.yaml`). The `-m model_v2` option
selects the model config; intermediate files go to `data/interim/v2/`, outputs carry the `v2` prefix:

```bash
docker compose run --rm tnw cube --start 2012-04 --end 2019-09   # predictors for the earlier years
docker compose run --rm tnw burned --years 2012,2013,2014,2015,2016,2017,2018,2019 --product modis
docker compose run --rm tnw burned --years 2012,2013,2014,2015,2016,2017,2018,2019 --product viirs
docker compose run --rm tnw firms-archive        # VIIRS S-NPP yearly country archive 2012-2025, no key
docker compose run --rm tnw -m model_v2 events
docker compose run --rm tnw -m model_v2 climatology
docker compose run --rm tnw -m model_v2 samples
docker compose run --rm tnw -m model_v2 train            # + population test (all forest cell-months)
docker compose run --rm tnw -m model_v2 sensitivity-mc   # Monte Carlo sensitivity, frozen tests, 30 draws
docker compose run --rm tnw -m model_v2 maps
docker compose run --rm tnw -m model_v2 effis-burned     # EFFIS burnt areas, checked against VIIRS/MODIS
docker compose run --rm tnw -m model_v2 fire-weather     # ERA5-Land at fire starts (Earth Engine)
docker compose run --rm tnw -m model_v2 spread-gsa       # Rothermel Morris + Sobol sensitivity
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
| `configs/` | study area and grid (`region.yaml`), dataset IDs (`datasets.yaml`), modelling protocol (`model.yaml`) |
| `src/tn_wildfire/` | package: `data` (Earth Engine, FIRMS, OSM), `features` (sampling, extraction, screening), `models`, `maps`, `viz`, `cli.py` |
| `gee/` | Earth Engine Code Editor script |
| `notebooks/` | Project 6 notebook (thin layer over the package) |
| `tests/` | unit and end-to-end tests on synthetic fixtures |
| `outputs/` | generated results: metrics, tables, figures (maps and deliverables are not tracked) |
| `data/` | downloaded and intermediate data (not tracked) |

## Data sources

NASA FIRMS VIIRS 375 m active fires (S-NPP, NOAA-20, NOAA-21); ERA5-Land daily aggregates; CHIRPS v3;
MODIS MOD11A1, MOD13Q1, MCD64A1; VIIRS VNP64A1; SRTM; ESA WorldCover v200; WorldPop R2025A; geoBoundaries;
OpenStreetMap (Geofabrik, ODbL). Exact identifiers are in `configs/datasets.yaml`; each provider's licence
applies to the data.
