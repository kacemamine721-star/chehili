"""Daily ERA5-Land weather for the Fire Weather Index, on the native 0.1 degree cells.

One file per year, weather/era5land_YYYY.npz: `data` (day, variable, lat, lon), `days`, `lat`, `lon`, `names`.
Sea cells are NaN (ERA5-Land is land-only). Nothing is filled or interpolated.
"""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from chehili.danger.fwi import CODES, fwi_series

log = logging.getLogger(__name__)
NODATA = -9999.0
# noon temperature and dew point (degC), noon wind parts (m/s), strongest hourly afternoon wind (km/h),
# rain of the 24 h before noon (mm), top-soil water (m3/m3) at noon
NAMES = ["t2m_c", "td2m_c", "u10", "v10", "wind_max_kmh", "rain24_mm", "swvl1"]


def cells(bbox: tuple[float, float, float, float], margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Centres (lat north to south, lon) of the 0.1 degree ERA5-Land cells that cover a lon/lat box."""
    w, s, e, n = bbox[0] - margin, bbox[1] - margin, bbox[2] + margin, bbox[3] + margin
    lon = np.arange(math.floor(w * 10), math.ceil(e * 10) + 1) / 10
    lat = np.arange(math.ceil(n * 10), math.floor(s * 10) - 1, -1) / 10
    return lat, lon


def relative_humidity(t_c, td_c):
    """Relative humidity (%) from temperature and dew point (degC), Magnus formula."""
    return np.minimum(100 * np.exp(17.625 * td_c / (243.04 + td_c) - 17.625 * t_c / (243.04 + t_c)), 100)


def _day_image(day: pd.Timestamp, cfg: dict):
    """One day. ERA5-Land rain accumulates from 00 UTC and the value stamped 00 UTC is the previous day's total."""
    import ee

    def at(t):
        return ee.Image(f"{cfg['dataset']}/{t:%Y%m%dT%H}")

    noon = day + pd.Timedelta(hours=cfg["noon_utc"])
    img = at(noon)
    rain = (
        img.select("total_precipitation")
        .add(at(day).select("total_precipitation"))
        .subtract(at(noon - pd.Timedelta(days=1)).select("total_precipitation"))
        .multiply(1000)
    )
    h0, h1 = cfg["afternoon_utc"]
    winds = [at(day + pd.Timedelta(hours=h)) for h in range(h0, h1 + 1)]
    winds = [x.select("u_component_of_wind_10m").hypot(x.select("v_component_of_wind_10m")) for x in winds]
    return ee.Image.cat(
        img.select("temperature_2m").subtract(273.15),
        img.select("dewpoint_temperature_2m").subtract(273.15),
        img.select(["u_component_of_wind_10m", "v_component_of_wind_10m"]),
        ee.ImageCollection(winds).max().multiply(3.6),
        rain,
        img.select("volumetric_soil_water_layer_1"),
    ).rename([f"d{day:%Y%m%d}_{n}" for n in NAMES])


def _month(days: pd.DatetimeIndex, lat, lon, cfg: dict) -> np.ndarray:
    import ee

    img = ee.Image.cat([_day_image(d, cfg) for d in days]).toFloat().unmask(NODATA)
    arr = ee.data.computePixels(
        {
            "expression": img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": len(lon), "height": len(lat)},
                "affineTransform": {
                    "scaleX": 0.1, "shearX": 0, "translateX": lon[0] - 0.05,
                    "shearY": 0, "scaleY": -0.1, "translateY": lat[0] + 0.05,
                },
                "crsCode": "EPSG:4326",
            },
        }
    )
    out = np.stack([[arr[f"d{d:%Y%m%d}_{n}"] for n in NAMES] for d in days]).astype("float32")
    out[out == NODATA] = np.nan
    return out


def _month_retry(days, lat, lon, cfg: dict, attempts: int = 5) -> np.ndarray:
    for i in range(attempts):
        try:
            return _month(days, lat, lon, cfg)
        except Exception as e:  # network or Earth Engine error: the last attempt raises
            if i == attempts - 1:
                raise
            log.warning("%s failed (%s), retrying", f"{days[0]:%Y-%m}", str(e)[:200])
            time.sleep(5 * 2**i)


def download(bbox, cfg: dict, out_dir: Path, workers: int = 6) -> None:
    """Write the missing yearly files. A year is written only when every day of it arrived complete."""
    lat, lon = cells(bbox, cfg["margin_deg"])
    first, last = (pd.Timestamp(str(cfg[k])) for k in ("first_day", "last_day"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for year in range(first.year, last.year + 1):
        days = pd.date_range(max(first, pd.Timestamp(date(year, 1, 1))), min(last, pd.Timestamp(date(year, 12, 31))))
        path = out_dir / f"era5land_{year}.npz"
        if path.exists():
            with np.load(path) as z:
                if len(z["days"]) == len(days):
                    log.info("%s exists", path.name)
                    continue
        parts = [days[days.month == m] for m in days.month.unique()]
        with ThreadPoolExecutor(workers) as ex:
            data = np.concatenate(list(ex.map(lambda p: _month_retry(p, lat, lon, cfg), parts)))
        check_complete(data, days)
        stamps = days.strftime("%Y-%m-%d").to_numpy(dtype="U10")
        np.savez_compressed(path, data=data, days=stamps, lat=lat, lon=lon, names=np.array(NAMES))
        log.info("wrote %s %s", path, data.shape)


def check_complete(data: np.ndarray, days) -> None:
    """Land cells must have every variable on every day; sea cells none."""
    ok = np.isfinite(data)
    bad = ok.any(axis=(0, 1)) & ~ok.all(axis=(0, 1))
    if bad.any():
        d = np.nonzero((~ok & bad).any(axis=(1, 2, 3)))[0]
        raise ValueError(f"{bad.sum()} cells with gaps, first day {days[d[0]]}")


def load(out_dir: Path) -> dict:
    """All years joined, with rh_pct and wind_kmh at noon and the six FWI codes added. Days must be consecutive."""
    files = sorted(out_dir.glob("era5land_*.npz"))
    if not files:
        raise FileNotFoundError(f"no weather in {out_dir}; run `chehili weather`")
    z = [dict(np.load(f)) for f in files]
    days = pd.DatetimeIndex(np.concatenate([a["days"] for a in z]))
    if not (np.diff(days) == np.timedelta64(1, "D")).all():
        raise ValueError("weather days are not consecutive")
    data = np.concatenate([a["data"] for a in z])
    v = {n: data[:, i] for i, n in enumerate(z[0]["names"])}
    # the rain is a difference of accumulated values: tiny negatives are rounding, anything larger is an error
    if np.nanmin(v["rain24_mm"]) < -0.05:
        raise ValueError(f"negative rain {np.nanmin(v['rain24_mm']):.3f} mm")
    v["rain24_mm"] = np.maximum(v["rain24_mm"], 0)
    v["rh_pct"] = relative_humidity(v["t2m_c"], v["td2m_c"])
    v["wind_kmh"] = np.hypot(v["u10"], v["v10"]) * 3.6
    v |= fwi_series(v["t2m_c"], v["rh_pct"], v["wind_kmh"], v["rain24_mm"], days.month)
    assert set(CODES) <= set(v)
    return {"days": days, "lat": z[0]["lat"], "lon": z[0]["lon"], **v}
