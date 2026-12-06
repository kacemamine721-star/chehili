"""Dead fuel moisture and wind conversions from standard meteorological variables.

References
- Simard (1968), equilibrium moisture content of wood, as used by the US NFDRS (Bradshaw et al. 1984):
  EMC (%) from air temperature (degF) and relative humidity (%), three humidity ranges.
- Fine dead fuel moisture: 1-h = 1.03 x EMC (NFDRS 1978, no-precipitation case).
- 10-h = 1-h + 1 %, 100-h = 1-h + 2 % (Rothermel 1983, "How to predict the spread and intensity of forest
  and range fires", convention also used in BehavePlus when only fine fuel moisture is known).
- 10 m wind to 20 ft wind: divide by 1.15 (Lawson & Armitage 2008, Field guide to the CFFDRS / BehavePlus).
- Saturation vapour pressure: Magnus formula (Alduchov & Eskridge 1996), same as the predictor cube.
These are documented approximations, not calibrated for Tunisian fuels (see DECISIONS D-015).
"""

from __future__ import annotations

import numpy as np


def magnus_es_hpa(t_c: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (hPa) over water at temperature t_c (degC)."""
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def relative_humidity(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Relative humidity (%) from air and dew-point temperature (degC), capped at 100."""
    return np.minimum(100.0 * magnus_es_hpa(td_c) / magnus_es_hpa(t_c), 100.0)


def emc_simard(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Equilibrium moisture content (% of dry weight), Simard (1968) / NFDRS. t_c in degC, rh in %."""
    t_f = np.asarray(t_c, float) * 9 / 5 + 32
    rh = np.asarray(rh, float)
    low = 0.03229 + 0.281073 * rh - 0.000578 * rh * t_f
    mid = 2.22749 + 0.160107 * rh - 0.01478 * t_f
    high = 21.0606 + 0.005565 * rh**2 - 0.00035 * rh * t_f - 0.483199 * rh
    return np.where(rh < 10, low, np.where(rh < 50, mid, high))


def dead_fuel_moisture(t_c: np.ndarray, rh: np.ndarray) -> dict[str, np.ndarray]:
    """1-h, 10-h and 100-h dead fuel moisture (%) from temperature (degC) and relative humidity (%)."""
    m1 = 1.03 * emc_simard(t_c, rh)
    return {"m1h": m1, "m10h": m1 + 1.0, "m100h": m1 + 2.0}


def wind_20ft_from_10m(u10: np.ndarray) -> np.ndarray:
    """20-ft (6.1 m) open wind from 10 m wind (same units)."""
    return np.asarray(u10, float) / 1.15
