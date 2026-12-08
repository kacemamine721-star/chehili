"""Global sensitivity analysis of Rothermel surface fire behaviour under Tunisian fire-day conditions.

The question: which inputs control the predicted rate of spread and flame length, and by how much? Unlike the
susceptibility models, the answer does not depend on the number of observed fires: the model is physics, the
input distributions are the observed weather of the days Tunisian forest fires started (ERA5-Land) and the
terrain of the forest cells; fuel-related inputs get literature ranges because no Tunisian fuel data exist.

Methods (SALib): Morris elementary effects (screening: mu*, sigma) and Sobol variance decomposition
(first-order S1 and total ST with bootstrap 95 % intervals, Saltelli sampling). Empirical factors are sampled
on [0, 1] and mapped through the inverse empirical CDF. Factors are treated as independent (wind and fuel
moisture are correlated in reality); `observed_conditions` keeps their joint distribution instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class Factor:
    name: str
    dist: str
    lo: float = 0.0
    hi: float = 1.0
    values: np.ndarray | None = None  # empirical sample

    def transform(self, u: np.ndarray) -> np.ndarray:
        if self.dist == "uniform":
            return self.lo + u * (self.hi - self.lo)
        if self.dist == "empirical":
            if self.values is None or len(self.values) < 20:
                raise ValueError(f"{self.name}: empirical distribution needs >= 20 values")
            return np.quantile(self.values, np.clip(u, 0, 1))
        raise ValueError(self.dist)


def build_factors(spec: dict, empirical: dict[str, np.ndarray]) -> list[Factor]:
    """Factors from configs/spread.yaml `gsa.factors`; empirical values by factor name."""
    out = []
    for name, f in spec.items():
        if f["dist"] == "empirical":
            v = np.asarray(empirical[name], float)
            out.append(Factor(name, "empirical", values=v[np.isfinite(v)]))
        else:
            out.append(Factor(name, "uniform", float(f["min"]), float(f["max"])))
    return out


class SurfaceFire:
    """Vectorised-by-loop Rothermel surface fire (pyrothermel / BehavePlus core), metric units."""

    def __init__(self, fuel_code: str):
        import pyrothermel as pr

        self.pr = pr
        self.code = fuel_code
        self.base = pr.FuelModel.from_existing(fuel_code)
        self._load_attrs = [a for a in vars(self.base) if a.startswith("fuel_load_")]

    def run(self, x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """x: arrays wind_10m_kmh, wind_adjustment, slope_deg, m1h_pct, live_herb_pct, live_woody_pct,
        load_factor, depth_factor. Returns spread_rate_m_min, flame_length_m, fireline_intensity_kw_m."""
        import copy

        from tn_wildfire.spread.moisture import wind_20ft_from_10m

        n = len(next(iter(x.values())))
        ros, fl, fi = np.empty(n), np.empty(n), np.empty(n)
        midflame = wind_20ft_from_10m(x["wind_10m_kmh"]) * x["wind_adjustment"]
        for i in range(n):
            fm = copy.copy(self.base)
            for a in self._load_attrs:
                setattr(fm, a, getattr(self.base, a) * x["load_factor"][i])
            fm.fuel_bed_depth = self.base.fuel_bed_depth * x["depth_factor"][i]
            m1 = x["m1h_pct"][i] / 100
            ms = self.pr.MoistureScenario(
                m1, m1 + 0.01, m1 + 0.02, x["live_herb_pct"][i] / 100, x["live_woody_pct"][i] / 100
            )
            r = self.pr.PyrothermelRun(fm, ms, float(midflame[i]), slope=float(x["slope_deg"][i]))
            res = r.run_surface_fire_in_direction_of_max_spread()
            ros[i] = res["spread_rate"] * 1000 / 60  # km/h -> m/min
            fl[i], fi[i] = res["flame_length"], res["fireline_intensity"]
        return {"spread_rate_m_min": ros, "flame_length_m": fl, "fireline_intensity_kw_m": fi}


def _problem(factors: list[Factor]) -> dict:
    return {"num_vars": len(factors), "names": [f.name for f in factors], "bounds": [[0.0, 1.0]] * len(factors)}


def _to_inputs(u: np.ndarray, factors: list[Factor]) -> dict[str, np.ndarray]:
    return {f.name: f.transform(u[:, j]) for j, f in enumerate(factors)}


def sobol(model: SurfaceFire, factors: list[Factor], n: int, outputs: list[str], seed: int) -> pd.DataFrame:
    """Sobol S1 / ST (95 % bootstrap intervals) per output; Saltelli sampling, no second order."""
    from SALib.analyze import sobol as sa
    from SALib.sample import sobol as ss

    prob = _problem(factors)
    u = ss.sample(prob, n, calc_second_order=False, seed=seed)
    y = model.run(_to_inputs(u, factors))
    rows = []
    for out in outputs:
        r = sa.analyze(prob, y[out], calc_second_order=False, conf_level=0.95, seed=seed)
        for j, name in enumerate(prob["names"]):
            rows.append(
                {
                    "fuel_model": model.code,
                    "output": out,
                    "factor": name,
                    "S1": r["S1"][j],
                    "S1_conf": r["S1_conf"][j],
                    "ST": r["ST"][j],
                    "ST_conf": r["ST_conf"][j],
                    "n_runs": len(u),
                }
            )
    return pd.DataFrame(rows)


def morris(
    model: SurfaceFire, factors: list[Factor], trajectories: int, levels: int, outputs: list[str], seed: int
) -> pd.DataFrame:
    """Morris elementary effects: mu* (importance), sigma (non-linearity / interactions), per output."""
    from SALib.analyze import morris as ma
    from SALib.sample import morris as ms

    prob = _problem(factors)
    u = ms.sample(prob, trajectories, num_levels=levels, seed=seed)
    y = model.run(_to_inputs(u, factors))
    rows = []
    for out in outputs:
        r = ma.analyze(prob, u, y[out], num_levels=levels, conf_level=0.95, seed=seed)
        for j, name in enumerate(prob["names"]):
            rows.append(
                {
                    "fuel_model": model.code,
                    "output": out,
                    "factor": name,
                    "mu_star": r["mu_star"][j],
                    "mu_star_conf": r["mu_star_conf"][j],
                    "sigma": r["sigma"][j],
                }
            )
    return pd.DataFrame(rows)


def observed_conditions(
    model: SurfaceFire, weather: pd.DataFrame, slope: np.ndarray, factors: list[Factor], seed: int
) -> dict:
    """Fire behaviour on the observed fire days (joint wind / moisture of each fire start kept), other
    factors drawn from their ranges. Returns percentiles of each output."""
    rng = np.random.default_rng(seed)
    n = len(weather)
    x = {"wind_10m_kmh": weather["wind_10m_kmh"].to_numpy(), "m1h_pct": weather["m1h_pct"].to_numpy(),
         "slope_deg": rng.choice(slope, n)}
    for f in factors:
        if f.name not in x:
            x[f.name] = f.transform(rng.random(n))
    y = model.run(x)
    q = [5, 25, 50, 75, 95]
    return {k: dict(zip([f"p{v}" for v in q], np.percentile(v_, q).tolist(), strict=True)) for k, v_ in y.items()}
