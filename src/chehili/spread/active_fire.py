"""Active fire pixels in Landsat 8/9 OLI and Sentinel-2 MSI scenes (30 m and 20 m), from published rule sets (D-057).

Landsat 8/9 (TOA reflectance of bands 1-7 from the Level-1 scaling factors, `ref` corrected for the sun elevation,
`raw` not; `saturated` from QA_RADSAT bands 6 and 7):
- Schroeder et al. (2016), Remote Sensing of Environment 185, 210-220, doi:10.1016/j.rse.2015.08.032 (uses `raw`);
- Murphy et al. (2016), Remote Sensing of Environment 177, 78-88, doi:10.1016/j.rse.2016.02.054;
- Kumar & Roy (2018), International Journal of Remote Sensing 39, 8, doi:10.1080/01431161.2017.1418983.
The three are ported from the code of Pereira et al. (2021), "Active fire detection in Landsat-8 imagery: a large-scale
dataset and a deep-learning study", ISPRS Journal of Photogrammetry and Remote Sensing 178, 171-186,
doi:10.1016/j.isprsjprs.2021.06.002, https://github.com/pereira-gha/activefire (CC BY 4.0),
`src/landsat/create_masks.py` and `inputs.py`; the conditions and windows are theirs, the vectorised form is ours.
Sentinel-2 (Level-1C TOA reflectance, bands 4, 11, 12 at 20 m):
- Hu, Ban & Nascetti (2021), International Journal of Applied Earth Observation and Geoinformation 101, 102347,
  doi:10.1016/j.jag.2021.102347, Table 3, biome "Mediterranean Forests, Woodlands & Scrub" (C1 and C2 and C3).
Arrays are (rows, columns) of one scene window; NaN = no data. Every function returns a boolean fire mask.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

EPS = np.finfo("float32").eps


def _ratio(a, b):
    return a / np.where(b == 0, EPS, b)


def _dilate(mask):
    return ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool))


def _window_stats(x, valid, size):
    """Mean and population standard deviation of `x` over the `valid` pixels of a size x size window (clipped at the
    edges), with the share of valid pixels in the window."""
    v = valid.astype("float64")
    xv = np.where(valid, x, 0.0)
    n = ndimage.uniform_filter(v, size, mode="constant") * size * size
    area = ndimage.uniform_filter(np.ones_like(v), size, mode="constant") * size * size
    s1 = ndimage.uniform_filter(xv, size, mode="constant") * size * size
    s2 = ndimage.uniform_filter(xv * xv, size, mode="constant") * size * size
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        std = np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))
    return mean, std, n / area


def _contextual(b5, b7, background, size):
    """Schroeder Eq. 4 and 5 against the background of a size x size window."""
    r75 = _ratio(b7, b5)
    m_r, s_r, share = _window_stats(r75, background, size)
    m_7, s_7, _ = _window_stats(b7, background, size)
    return (r75 > m_r + np.maximum(3 * s_r, 0.8)) & (b7 > m_7 + np.maximum(3 * s_7, 0.08)), share


def schroeder(raw: dict) -> np.ndarray:
    """Schroeder et al. (2016) on TOA reflectance without the sun-elevation correction; keys "1".."7"."""
    b1, b2, b3, b4, b5, b6, b7 = (np.nan_to_num(raw[str(k)]) for k in range(1, 8))
    unamb = ((b7 > 0.5) & (_ratio(b7, b5) > 2.5) & (b7 - b5 > 0.3)) | (
        (b6 > 0.8) & (b1 < 0.2) & ((b5 > 0.4) | (b7 < 0.1)))
    candidate = (_ratio(b7, b5) > 1.8) & (b7 - b5 > 0.17) & (_ratio(b7, b6) > 1.6) & ~unamb
    water = (b4 > b5) & (b5 > b6) & (b6 > b7) & (b1 - b7 < 0.2) & ((b3 > b2) | ((b1 > b2) & (b2 > b3) & (b3 > b4)))
    passed, _ = _contextual(b5, b7, (b7 > 0) & ~unamb & ~water, 61)
    return (unamb | (candidate & passed)) & ~water


def murphy(ref: dict, saturated: np.ndarray) -> np.ndarray:
    """Murphy et al. (2016) on sun-corrected TOA reflectance; `saturated`: band 6 or 7 saturated."""
    b5, b6, b7 = (np.nan_to_num(ref[str(k)]) for k in (5, 6, 7))
    unamb = (b7 >= 0.15) & (_ratio(b7, b6) >= 1.4) & (_ratio(b7, b5) >= 1.4)
    near = _dilate(unamb) & (((_ratio(b6, b5) >= 2.0) & (b6 >= 0.5)) | saturated)
    return unamb | near


def kumar_roy(ref: dict) -> np.ndarray:
    """Kumar & Roy (2018) on sun-corrected TOA reflectance: fixed tests, then the Schroeder contextual tests in the
    smallest window (5 to 61 pixels) in which at least a quarter of the pixels are background."""
    b2, b3, b4, b5, b6, b7 = (np.nan_to_num(ref[str(k)]) for k in range(2, 8))
    unamb = b4 <= 0.53 * b7 - 0.214
    unamb |= _dilate(unamb) & (b4 <= 0.35 * b6 - 0.044)
    candidate = ((b4 <= 0.53 * b7 - 0.125) | (b6 <= 1.08 * b7 - 0.048)) & ~unamb
    water = (b2 > b3) & (b3 > b4) & (b4 > b5)
    invalid = _dilate(b7 <= 0)
    background = ~unamb & ~candidate & ~water & ~invalid
    passed, decided = np.zeros_like(unamb), np.zeros_like(unamb)
    for size in range(5, 62, 2):
        test, share = _contextual(b5, b7, background, size)
        now = candidate & ~decided & (share >= 0.25)
        passed |= now & test
        decided |= now
    return (unamb | passed) & ~water


def landsat_votes(raw: dict, ref: dict, saturated: np.ndarray) -> dict[str, np.ndarray]:
    """The three Landsat masks and the pixels where at least two agree (as the "voting" masks of Pereira et al.)."""
    m = {"schroeder": schroeder(raw), "murphy": murphy(ref, saturated), "kumar_roy": kumar_roy(ref)}
    m["vote2"] = (m["schroeder"].astype(int) + m["murphy"] + m["kumar_roy"]) >= 2
    return m


def hu_mediterranean(b4: np.ndarray, b11: np.ndarray, b12: np.ndarray) -> np.ndarray:
    """Hu et al. (2021), Table 3, Mediterranean forests, woodlands and scrub, on Sentinel-2 L1C TOA reflectance."""
    b4, b11, b12 = (np.nan_to_num(b, nan=-1.0) for b in (b4, b11, b12))
    return (b4 <= 0.743 * b12 - 0.068) & (b12 >= 0.355) & ((b11 >= 0.475) | (b12 >= 1.0))


def landsat_reflectance(dn: dict, mult: dict, add: dict, sun_elevation_deg: float) -> tuple[dict, dict]:
    """(raw, ref) TOA reflectance of bands 1-7 from Level-1 numbers: raw = DN x mult + add; ref = raw / sin(sun
    elevation) (as `inputs.py` of Pereira et al.). DN 0 is no data."""
    raw = {k: np.where(dn[k] == 0, np.nan, dn[k] * mult[k] + add[k]) for k in dn}
    s = np.sin(np.radians(sun_elevation_deg))
    return raw, {k: v / s for k, v in raw.items()}
