"""Canadian Fire Weather Index System (Van Wagner 1987, equations of Van Wagner and Pickett 1985), vectorised.

Inputs are noon local standard time temperature (degC), relative humidity (%), 10 m wind (km/h) and the rain of the
24 h before noon (mm). Day-length factors are the standard ones (46 N tables), which the reference code uses
everywhere north of 30 N. Missing weather gives NaN from that day on: a gap is never bridged.
"""

from __future__ import annotations

import numpy as np

DMC_DAYLENGTH = np.array([6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0])
DC_DAYLENGTH = np.array([-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6])
START = {"ffmc": 85.0, "dmc": 6.0, "dc": 15.0}  # standard start-up values
CODES = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]
FF = 147.2  # moisture scale of the FF code, as published (newer cffdrs releases use 250 * 59.5 / 101 = 147.277)


def ffmc_next(t, rh, w, rain, prev):
    """Fine Fuel Moisture Code of today from yesterday's."""
    m = FF * (101 - prev) / (59.5 + prev)
    rf = np.maximum(rain - 0.5, 1e-9)
    wet = m + 42.5 * rf * np.exp(-100 / (251 - m)) * (1 - np.exp(-6.93 / rf))
    wet = wet + np.where(m > 150, 0.0015 * (m - 150) ** 2 * np.sqrt(rf), 0.0)
    m = np.where(rain > 0.5, np.minimum(wet, 250), m)
    common = 0.18 * (21.1 - t) * (1 - np.exp(-0.115 * rh))
    ed = 0.942 * rh**0.679 + 11 * np.exp((rh - 100) / 10) + common
    ew = 0.618 * rh**0.753 + 10 * np.exp((rh - 100) / 10) + common

    def rate(h):
        return (0.424 * (1 - h**1.7) + 0.0694 * np.sqrt(w) * (1 - h**8)) * 0.581 * np.exp(0.0365 * t)

    dry = ed + (m - ed) * 10 ** -rate(rh / 100)
    wetting = ew - (ew - m) * 10 ** -rate((100 - rh) / 100)
    out = np.where(m > ed, dry, np.where(m < ew, wetting, m))
    return np.clip(59.5 * (250 - out) / (FF + out), 0, 101)


def dmc_next(t, rh, rain, prev, month: int):
    """Duff Moisture Code of today from yesterday's."""
    k = 1.894 * (np.maximum(t, -1.1) + 1.1) * (100 - rh) * DMC_DAYLENGTH[month - 1] * 1e-4
    re = 0.92 * rain - 1.27
    m0 = 20 + 280 / np.exp(0.023 * prev)
    p = np.maximum(prev, 1e-9)
    high = np.where(prev <= 65, 14 - 1.3 * np.log(p), 6.2 * np.log(p) - 17.2)
    b = np.where(prev <= 33, 100 / (0.5 + 0.3 * prev), high)
    mr = m0 + 1000 * re / (48.77 + b * re)
    wet = np.maximum(43.43 * (5.6348 - np.log(np.maximum(mr - 20, 1e-9))), 0)
    return np.maximum(np.where(rain > 1.5, wet, prev) + k, 0)


def dc_next(t, rain, prev, month: int):
    """Drought Code of today from yesterday's."""
    v = np.maximum(0.36 * (np.maximum(t, -2.8) + 2.8) + DC_DAYLENGTH[month - 1], 0)
    rd = 0.83 * rain - 1.27
    q = 800 * np.exp(-prev / 400)
    wet = np.maximum(prev - 400 * np.log(1 + 3.937 * np.maximum(rd, 0) / q), 0)
    return np.maximum(np.where(rain > 2.8, wet, prev) + 0.5 * v, 0)


def isi_bui_fwi(ffmc, dmc, dc, w):
    """Initial Spread Index, Buildup Index and Fire Weather Index."""
    m = FF * (101 - ffmc) / (59.5 + ffmc)
    isi = 0.208 * np.exp(0.05039 * w) * 91.9 * np.exp(-0.1386 * m) * (1 + m**5.31 / 4.93e7)
    den = np.maximum(dmc + 0.4 * dc, 1e-9)
    low = 0.8 * dmc * dc / den
    high = dmc - (1 - 0.8 * dc / den) * (0.92 + (0.0114 * dmc) ** 1.7)
    bui = np.maximum(np.where(dmc <= 0.4 * dc, low, high), 0)
    fd = np.where(bui <= 80, 0.626 * bui**0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui)))
    b = 0.1 * isi * fd
    s = np.exp(2.72 * (0.434 * np.log(np.maximum(b, 1.0))) ** 0.647)
    return isi, bui, np.where(b > 1, s, b)


def fwi_series(t, rh, w, rain, months) -> dict[str, np.ndarray]:
    """All codes for consecutive days. Arrays are (day, ...); `months` holds the calendar month of each day."""
    t, w, rain = (np.asarray(a, dtype=float) for a in (t, w, rain))
    rh = np.clip(np.asarray(rh, dtype=float), 0, 100)
    if np.nanmin(rain, initial=0) < 0 or np.nanmin(w, initial=0) < 0:
        raise ValueError("negative rain or wind")
    ok = np.isfinite(t) & np.isfinite(rh) & np.isfinite(w) & np.isfinite(rain)
    out = {k: np.full(t.shape, np.nan) for k in CODES}
    f, p, d = (np.full(t.shape[1:], START[k]) for k in ("ffmc", "dmc", "dc"))
    with np.errstate(all="ignore"):
        for i, m in enumerate(months):
            x = [np.where(ok[i], a[i], np.nan) for a in (t, rh, w, rain)]
            # comparisons with NaN are False, so the gap is forced through explicitly
            f = np.where(ok[i], ffmc_next(*x, f), np.nan)
            p = np.where(ok[i], dmc_next(x[0], x[1], x[3], p, m), np.nan)
            d = np.where(ok[i], dc_next(x[0], x[3], d, m), np.nan)
            for k, v in zip(CODES, (f, p, d, *isi_bui_fwi(f, p, d, x[2])), strict=True):
                out[k][i] = v
    return out
