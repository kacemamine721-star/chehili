"""Fuel models from our fuel classes (D-062): the FirEUrisk crosswalk to Scott & Burgan (2005) models.

Aragoneses, García, Salis, Ribeiro & Chuvieco (2023), Classification and mapping of European fuels using a hierarchical,
multipurpose fuel classification system, Earth System Science Data 15:1287-1315, doi:10.5194/essd-15-1287-2023:
Table 5 (crosswalk), Section 3.2 (climate regime, shrub depth). The model parameters come from pyrothermel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FOREST = ("conifer_forest", "broadleaf_forest")


def shrub_depth_m(map_mm) -> np.ndarray:
    """Shrub fuel bed depth (m) from mean annual precipitation (mm/yr), their Eqs. 1-2 (Bohlman et al. 2018;
    Saglam et al. 2008), kept between 0 and 6 m as in the paper."""
    biomass_g_m2 = 9.6696 * np.asarray(map_mm, float) - 1301.7
    return np.clip((biomass_g_m2 / 1000 - 0.708) / 2.8, 0, 6)


def shrub_height(depth_m, edges_m=(0.5, 1.5)) -> np.ndarray:
    """low (< 0.5 m), medium or high (>= 1.5 m) shrubland, as their Table 1."""
    return np.array(["low", "medium", "high"])[np.digitize(np.asarray(depth_m, float), edges_m)]


def dry_summer(p_mm: np.ndarray, t_c: np.ndarray) -> np.ndarray:
    """Regime A where at least one month (columns) is dry: precipitation (mm) below twice the temperature (degC)."""
    return (np.asarray(p_mm, float) < 2 * np.asarray(t_c, float)).any(axis=1)


def model_of(fuel: pd.Series, closed: pd.Series, height: pd.Series, regime: pd.Series, crosswalk: dict) -> pd.Series:
    """Scott & Burgan code of each place; NB where the class is not a fuel class (built-up, water, bare, no data)."""
    out = []
    for f, c, h, r in zip(fuel, closed, height, regime, strict=True):
        entry = crosswalk.get(f)
        if entry is None:
            out.append("NB")
        elif f in FOREST:
            out.append(entry["closed" if c else "open"][r])
        elif f == "scrub":
            out.append(entry[h][r])
        else:
            out.append(entry[r])
    return pd.Series(out, index=fuel.index)


def behaviour(code: str, wind_midflame_kmh: float, m1h: float, live: tuple[float, float]) -> dict:
    """Head fire on flat ground with the full published model (pyrothermel): rate (m/min) and flame length (m)."""
    import pyrothermel as pr

    ms = pr.MoistureScenario(m1h, m1h + 0.01, m1h + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing(code), ms, wind_midflame_kmh, wind_input_mode="direct_midflame")
    res = run.run_surface_fire_in_direction_of_max_spread()
    return {"spread_rate_m_min": res["spread_rate"] * 1000 / 60, "flame_length_m": res["flame_length"]}
