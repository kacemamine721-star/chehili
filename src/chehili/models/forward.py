"""Forward-chaining validation: every year Y of a range is predicted by models that saw only years < Y.

Why (D-020): the main test (2024-2025) holds few forest fires, so its intervals are wide. Forward chaining
scores the same modelling procedure on every season from 2016 on, always in the direction of time.

Design:
- one fold per test year; predictor screening, hyper-parameter tuning (leave-one-year-out) and the non-fire
  buffer use the training years of the fold only;
- each model is refitted on `n_draws` draws of the training non-fire samples; a fold's score is the mean;
- scores are measured on the population of forest cell-months of the test year (D-016);
- the year is the independent unit: the summary is the fire-weighted mean over years and its 95 % interval
  resamples whole years. Differences to the reference models use the same resampled years (paired).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from chehili.features.screening import screen
from chehili.models.evaluate import population_metrics
from chehili.models.train import PARAM_GRIDS, make_model, tune

log = logging.getLogger(__name__)

METRICS = ["roc_auc", "pr_auc", "within_month_auc", "capture_top10"]
WEATHER = ["t2m", "t2m_max", "rh", "vpd", "hotdry_days", "wind", "swvl1", "ssrd", "precip", "spi3", "rain_wet"]
REFERENCES = ["past_fire_density", "weather_only_rf", "month_only"]


def make_folds(years: list[int], first: int, last: int) -> list[tuple[list[int], int]]:
    """[(all years before Y, Y)] for Y = first..last; raises when a year is missing from `years`."""
    ys = sorted(years)
    missing = [y for y in range(ys[0], last + 1) if y not in ys]
    if missing:
        raise ValueError(f"years missing from the record: {missing}")
    if first <= ys[0]:
        raise ValueError("the first test year needs at least one earlier year")
    return [([y for y in ys if y < t], t) for t in range(first, last + 1)]


def kernel_sum(fire_xy: np.ndarray, cell_xy: np.ndarray, bandwidth_m: float) -> np.ndarray:
    """Gaussian kernel sum of the fires at each cell (metres, cut at 4 bandwidths)."""
    cells, inverse = np.unique(cell_xy, axis=0, return_inverse=True)
    d = cKDTree(cells).sparse_distance_matrix(cKDTree(fire_xy), 4 * bandwidth_m, output_type="coo_matrix")
    # a fire exactly on a cell centre is an explicit zero distance in scipy and is kept (weight 1)
    return np.bincount(d.row, weights=np.exp(-0.5 * (d.data / bandwidth_m) ** 2), minlength=len(cells))[inverse.ravel()]


def fire_history(
    fire_xy: np.ndarray, fire_year: np.ndarray, cell_xy: np.ndarray, year: np.ndarray, bandwidth_m: float
) -> np.ndarray:
    """Predictor: kernel sum of the fires of the years before each sample's own year, per year of record.
    NaN in the first year of the record, which has no history."""
    out, first = np.full(len(year), np.nan), fire_year.min()
    for y in np.unique(year):
        if y > first:
            s = year == y
            out[s] = kernel_sum(fire_xy[fire_year < y], cell_xy[s], bandwidth_m) / (y - first)
    return out


def past_fire_density(
    fire_xy: np.ndarray, fire_month: np.ndarray, cell_xy: np.ndarray, month: np.ndarray, bandwidth_m: float
) -> np.ndarray:
    """Reference 'it burns where and when it burned before': Gaussian kernel density of the training fires
    (metres, cut at 4 bandwidths) x share of training fires in the calendar month."""
    share = np.bincount(fire_month, minlength=13) / len(fire_month)
    return kernel_sum(fire_xy, cell_xy, bandwidth_m) * share[month]


def run(
    folds: list[tuple[list[int], int]],
    build_train: Callable[[list[int], int, int], pd.DataFrame],
    build_population: Callable[[int], pd.DataFrame],
    cell_xy: Callable[[np.ndarray], np.ndarray],
    candidates: list[str],
    cfg: dict,
    models: list[str],
    n_draws: int,
    drop_groups: dict[str, list[str]],
    bandwidth_m: float,
) -> tuple[pd.DataFrame, list[dict]]:
    """Returns (one row per test year x variant x scorer x metric, per-fold metadata).

    `build_train(train_years, test_year, draw)` -> samples with predictors; `build_population(year)` ->
    population frame; `drop_groups`: extra variants without the named predictors (same tuned parameters).
    """
    seed, tops = cfg["seed"], cfg["evaluation"]["top_shares"]
    rows, meta = [], []
    for train_years, test_year in folds:
        draws = [build_train(train_years, test_year, k) for k in range(n_draws)]
        if any(int(d["year"].max()) >= test_year for d in draws):
            raise AssertionError(f"training samples reach the test year {test_year}")
        pop = build_population(test_year)
        y, w = pop["label"].to_numpy(), pop["weight"].to_numpy()
        period = (pop["year"] * 100 + pop["month"]).to_numpy()
        if y.sum() == 0:
            raise ValueError(f"no forest fire sample in {test_year}")
        feats, drops = screen(draws[0], candidates, cfg["screening"]["max_abs_r"])

        def record(variant, scorer, probs, test_year=test_year, y=y, w=w, period=period):
            ms = [population_metrics(y, p, w, period, tops) for p in probs]
            for k in METRICS:
                rows.append({"test_year": test_year, "n_fire": int(y.sum()), "variant": variant,
                             "scorer": scorer, "metric": k, "value": float(np.mean([m[k] for m in ms]))})

        tuned: dict[str, dict] = {}
        for name in models:
            base = cfg["baseline_models"][name]
            fixed = {k: v for k, v in base.items() if f"clf__{k}" not in PARAM_GRIDS[name]}
            d0 = draws[0]
            _, best, _ = tune(name, d0[feats], d0["label"].to_numpy(), d0["year"].to_numpy(), seed, fixed,
                              parallel=True)
            tuned[name] = best
            for variant, gone in {"full": [], **{f"no_{g}": m for g, m in drop_groups.items()}}.items():
                fl = [f for f in feats if f not in gone]
                probs = []
                for k, d in enumerate(draws):
                    m = make_model(name, seed + k, fixed).set_params(**best)
                    m.fit(d[fl], d["label"])
                    probs.append(m.predict_proba(pop[fl])[:, 1])
                record(variant, name, probs)

        wf = [f for f in WEATHER if f in candidates]
        p_weather, p_month = [], []
        for k, d in enumerate(draws):
            wm = make_model("rf", seed + k, {"n_estimators": 300, "min_samples_leaf": 5}).fit(d[wf], d["label"])
            p_weather.append(wm.predict_proba(pop[wf])[:, 1])
            mm = Pipeline([("oh", OneHotEncoder(handle_unknown="ignore")), ("lr", LogisticRegression(max_iter=1000))])
            p_month.append(mm.fit(d[["month"]], d["label"]).predict_proba(pop[["month"]])[:, 1])
        record("full", "weather_only_rf", p_weather)
        record("full", "month_only", p_month)
        fires = draws[0][draws[0]["label"] == 1]
        p_dens = past_fire_density(cell_xy(fires["cell_id"].to_numpy()), fires["month"].to_numpy(),
                                   cell_xy(pop["cell_id"].to_numpy()), pop["month"].to_numpy(), bandwidth_m)
        record("full", "past_fire_density", [p_dens])

        meta.append({
            "test_year": test_year, "train_years": [train_years[0], train_years[-1]],
            "n_train_fire": int(len(fires)), "n_test_fire": int(y.sum()), "features": feats,
            "screened_out": [d["dropped"] for d in drops],
            "tuned_params": {n: {k.replace("clf__", ""): v for k, v in p.items()} for n, p in tuned.items()},
        })
        log.info("forward %d (train %d-%d, %d fires): %s", test_year, train_years[0], train_years[-1],
                 int(y.sum()), {r["scorer"]: round(r["value"], 3) for r in rows
                                if r["test_year"] == test_year and r["metric"] == "within_month_auc"
                                and r["variant"] == "full"})
    return pd.DataFrame(rows), meta


def summarise(
    rows: pd.DataFrame, n_boot: int, seed: int, references: list[str] = REFERENCES, weight: str = "n_fire",
    bar: list[str] | None = None,
) -> pd.DataFrame:
    """Fire-weighted mean over test years, 95 % interval over resampled years, and paired differences to
    each reference model (and, for ablation variants, to the full model). `bar`: simple models compared with the
    references, and to which the other models are compared too (D-091)."""
    wide = rows.pivot_table(index="test_year", columns=["metric", "variant", "scorer"], values="value")
    weight = rows.groupby("test_year")[weight].first().reindex(wide.index).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(wide), size=(n_boot, len(wide)))

    def mean_ci(v: np.ndarray) -> tuple[float, float, float]:
        b = (v[idx] * weight[idx]).sum(1) / weight[idx].sum(1)
        return float(np.average(v, weights=weight)), *(float(q) for q in np.percentile(b, [2.5, 97.5]))

    out = []
    for metric, variant, scorer in wide.columns:
        v = wide[(metric, variant, scorer)].to_numpy()
        m, lo, hi = mean_ci(v)
        r = {"metric": metric, "variant": variant, "scorer": scorer, "mean": m, "lo": lo, "hi": hi,
             "worst_year": float(v.min()), "best_year": float(v.max())}
        versus = [("full", s) for s in references if scorer not in references and variant == "full"]
        if variant == "full" and scorer not in [*references, *(bar or [])]:
            versus += [("full", s) for s in bar or []]
        if variant != "full":
            versus = [("full", scorer)]
        for rv, rs in versus:
            d, dlo, dhi = mean_ci(v - wide[(metric, rv, rs)].to_numpy())
            key = rs if variant == "full" else "full_model"
            r |= {f"vs_{key}": d, f"vs_{key}_lo": dlo, f"vs_{key}_hi": dhi}
        out.append(r)
    return pd.DataFrame(out).sort_values(["metric", "variant", "mean"], ascending=[True, True, False],
                                         ignore_index=True)
