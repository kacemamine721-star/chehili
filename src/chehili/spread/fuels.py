"""Fuel models from our fuel classes (D-062): the FirEUrisk crosswalk to Scott & Burgan (2005) models.

Aragoneses, García, Salis, Ribeiro & Chuvieco (2023), Classification and mapping of European fuels using a hierarchical,
multipurpose fuel classification system, Earth System Science Data 15:1287-1315, doi:10.5194/essd-15-1287-2023:
Table 5 (crosswalk), Section 3.2 (climate regime, shrub depth). The model parameters come from pyrothermel.

Wind at flame height: Andrews (2012), Modeling wind adjustment factor and midflame wind speed for Rothermel's surface
fire spread model, RMRS-GTR-266 (D-069).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NB = "NB"  # no fuel: does not burn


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


def model_of(fuel, closed, height, regime, crosswalk: dict) -> pd.Series:
    """Scott & Burgan code of each place; NB where the class is not a fuel class (built-up, water, bare, no data).
    A crosswalk entry with `open`/`closed` is a forest, with `low`/`medium`/`high` a shrubland, else one model per
    regime."""
    out = []
    for f, c, h, r in zip(fuel, closed, height, regime, strict=True):
        entry = crosswalk.get(f) if isinstance(f, str) else None
        if entry is None:
            out.append(NB)
        elif "open" in entry:
            out.append(entry["closed" if c else "open"][r])
        elif "low" in entry:
            out.append(entry[h][r])
        else:
            out.append(entry[r])
    return pd.Series(out, index=fuel.index if isinstance(fuel, pd.Series) else None)


def glc_fuel_class(codes, glc_classes: dict[str, list[int]]) -> np.ndarray:
    """Fuel class of each GLC_FCS30D code (D-063); None where the code has none (unburnable land, no value)."""
    table = np.full(256, None, dtype=object)
    for f, cs in glc_classes.items():
        table[cs] = f
    return table[np.asarray(codes, dtype=int)]


def harvested(fuel: np.ndarray, day: pd.Timestamp, harvest_from: list[int]) -> np.ndarray:
    """`fuel` (classes) with `field` turned into `stubble` when `day` is on or after `harvest_from` (month, day) of its
    year (D-070). One date for every field: a simplification."""
    if (day.month, day.day) < tuple(harvest_from):
        return fuel
    return np.where(fuel == "field", "stubble", fuel)


def model_grid(fuel: np.ndarray, closed: np.ndarray, height: np.ndarray, regime: str, crosswalk: dict) -> np.ndarray:
    """`model_of` on arrays of any shape (a map), one regime for all; computed once per distinct combination."""
    d = pd.DataFrame({"f": fuel.ravel(), "c": closed.ravel(), "h": height.ravel()})
    u = d.drop_duplicates().reset_index(drop=True)
    u["m"] = model_of(u["f"], u["c"], u["h"], [regime] * len(u), crosswalk)
    return d.merge(u, on=["f", "c", "h"], how="left")["m"].to_numpy().reshape(fuel.shape)


def wind_factor(code: str, wind: dict) -> float:
    """Mid-flame wind / 10 m wind of a Scott & Burgan model (Andrews 2012; D-069). The 10 m wind is first divided by
    1.15 (20 ft wind). Models of `wind["sheltered_models"]` burn under a closed canopy (Eq. 2, with `wind["canopy"]`:
    cover and crown ratio as fractions, height in m); the others in the open (Eq. 1, from the fuel bed depth)."""
    import pyrothermel as pr

    ft = 0.3048
    if code in wind["sheltered_models"]:
        c = wind["canopy"]
        h, fill = c["height_m"] / ft, c["crown_ratio"] * c["cover"] / 3
        if fill <= 0.05:
            raise ValueError(f"crown fill portion {fill:.3f}: Andrews (2012) calls fuel sheltered only above 5 %")
        f = 0.555 / (np.sqrt(fill * h) * np.log((20 + 0.36 * h) / (0.13 * h)))
    else:
        h = pr.FuelModel.from_existing(code).fuel_bed_depth / ft
        f = 1.83 / np.log((20 + 0.36 * h) / (0.13 * h))
    return float(f / 1.15)


def behaviour(code: str, wind_midflame_kmh: float, m1h: float, live: tuple[float, float]) -> dict:
    """Head fire on flat ground with the full published model (pyrothermel): rate (m/min) and flame length (m)."""
    import pyrothermel as pr

    ms = pr.MoistureScenario(m1h, m1h + 0.01, m1h + 0.02, *live)
    run = pr.PyrothermelRun(pr.FuelModel.from_existing(code), ms, wind_midflame_kmh, wind_input_mode="direct_midflame")
    res = run.run_surface_fire_in_direction_of_max_spread()
    return {"spread_rate_m_min": res["spread_rate"] * 1000 / 60, "flame_length_m": res["flame_length"]}
