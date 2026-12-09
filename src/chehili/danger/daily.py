"""Daily fire danger on 1 km blocks: simple references, a small additive model and XGBoost, in forward chaining.

Question answered: given the weather of the day (ERA5-Land analysis, i.e. a perfect forecast), where and when do
forest fires start? Every test year is scored by models that saw earlier years only.

Scores (population of forest block-days, May-October):
- roc_auc, capture_top1, capture_top5: over all places and days;
- where_auc: places compared within the same day;
- when_auc: the fire day compared with the other days of the same month at the same block. A map that does not
  change from day to day scores 0.5 here, so this is the pure skill of daily weather.
The suffix _big keeps only the fires with many detections.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from chehili.features.extract import cube_path
from chehili.geo.grid import Grid, read_raster
from chehili.models.evaluate import capture_at_top, within_month_auc
from chehili.models.forward import fire_history

log = logging.getLogger(__name__)

WEATHER = ["t2m_c", "rh_pct", "wind_kmh", "wind_max_kmh", "u10", "v10", "rain24_mm", "swvl1",
           "ffmc", "dmc", "dc", "isi", "bui", "fwi", "fwi_7d", "rain_30d", "t2m_7d"]
STATIC = ["elevation", "slope", "northness", "eastness", "tpi", "frac_tree", "frac_shrub", "frac_crop", "frac_built",
          "dist_road_m", "pop_log"]
MONTHLY = ["ndvi", "ndvi_anom", "nbr"]  # of the month before; needs the past-only vegetation of D-028
REFERENCES = ["climatology", "fwi"]
# longer weather memory, only for the model benchmark (D-049): what a sequence model would learn from past weather
WINDOWS = ["t2m_30d", "rh_30d", "fwi_30d", "wind_max_7d", "rain_90d", "days_since_rain"]
HISTORY_FLOOR = 1e-3  # fires per year in the kernel: keeps the logarithm finite where nothing burned yet


def danger_day(start: pd.Series, night_shift_h: int) -> pd.Series:
    """UTC day whose weather a detection belongs to: night overpasses (00-02 UTC) go to the day before."""
    return (pd.to_datetime(start, utc=True) - pd.Timedelta(hours=night_shift_h)).dt.tz_localize(None).dt.normalize()


def rolling(a: np.ndarray, n: int, how: str) -> np.ndarray:
    """Mean or sum over the n days that end on each day (NaN until n days exist)."""
    c = np.cumsum(np.nan_to_num(a), axis=0, dtype="float64")
    out = np.full(a.shape, np.nan)
    out[n - 1 :] = c[n - 1 :] - np.concatenate([np.zeros((1, *a.shape[1:])), c[:-n]])
    out[:, ~np.isfinite(a).all(axis=0)] = np.nan
    return out / n if how == "mean" else out


def days_since(event: np.ndarray) -> np.ndarray:
    """Days since the last True along axis 0, the day itself counting 0 (NaN until a first True)."""
    t = np.arange(len(event), dtype="float64").reshape(-1, *[1] * (event.ndim - 1))
    last = np.maximum.accumulate(np.where(event, t, -1.0), axis=0)
    return np.where(last >= 0, t - last, np.nan)


@dataclass
class Blocks:
    """Forest blocks: id, centre (m), number of forest cells, mean static layers and their ERA5-Land cell."""

    index: np.ndarray  # (block rows, block cols) -> position or -1
    xy: np.ndarray
    cells: np.ndarray
    static: pd.DataFrame
    members: tuple[np.ndarray, np.ndarray, np.ndarray]  # forest cell rows, cols, block position
    size: int

    def mean(self, layer: np.ndarray) -> np.ndarray:
        """Mean of a 250 m layer over the forest cells of each block, ignoring missing cells."""
        r, c, k = self.members
        v = layer[r, c]
        ok = np.isfinite(v)
        n = np.bincount(k[ok], minlength=len(self.cells))
        with np.errstate(invalid="ignore"):
            return np.where(n > 0, np.bincount(k[ok], weights=v[ok], minlength=len(self.cells)) / n, np.nan)


def make_blocks(grid: Grid, mask: np.ndarray, layers: dict[str, np.ndarray], size: int) -> Blocks:
    if grid.height % size or grid.width % size:
        raise ValueError("the grid is not a whole number of blocks")
    r, c = np.nonzero(mask)
    code = (r // size) * (grid.width // size) + c // size
    ids, pos, n = np.unique(code, return_inverse=True, return_counts=True)
    index = np.full(grid.height // size * (grid.width // size), -1)
    index[ids] = np.arange(len(ids))
    br, bc = np.divmod(ids, grid.width // size)
    step = size * grid.cell
    xy = np.c_[grid.x0 + (bc + 0.5) * step, grid.y0 - (br + 0.5) * step]
    b = Blocks(index.reshape(grid.height // size, -1), xy, n, pd.DataFrame(), (r, c, pos), size)
    b.static = pd.DataFrame({k: b.mean(v) for k, v in layers.items()})
    return b


class Daily:
    """Predictor values of any (block, day) pair."""

    def __init__(self, grid: Grid, blocks: Blocks, wx: dict, cube_dir: Path, years: range, season: list[int]):
        self.b, self.days = blocks, wx["days"]
        la, lo = np.nonzero(np.isfinite(wx["fwi"]).all(axis=0))
        # nearest land cell: ERA5-Land has no value over the sea, so a few coastal blocks use their neighbour
        cx = np.c_[grid.to_xy(wx["lon"][lo], wx["lat"][la])]
        dist, near = cKDTree(cx).query(blocks.xy)
        log.info("%d forest blocks on %d weather cells, farthest %.1f km", len(near), len(set(near)), dist.max() / 1000)
        self.max_weather_km, self.cell = float(dist.max() / 1000), near
        v = dict(wx)
        v["fwi_7d"], v["t2m_7d"] = rolling(wx["fwi"], 7, "mean"), rolling(wx["t2m_c"], 7, "mean")
        v["rain_30d"] = rolling(wx["rain24_mm"], 30, "sum")
        for k, n in (("t2m", "t2m_c"), ("rh", "rh_pct"), ("fwi", "fwi")):
            v[f"{k}_30d"] = rolling(wx[n], 30, "mean")
        v["wind_max_7d"], v["rain_90d"] = rolling(wx["wind_max_kmh"], 7, "mean"), rolling(wx["rain24_mm"], 90, "sum")
        v["days_since_rain"] = days_since(wx["rain24_mm"] >= 1.0)  # days since the last day with 1 mm of rain
        self.wx = {k: v[k][:, la, lo].astype("float32") for k in WEATHER + WINDOWS}
        self.monthly = {}
        for y in years:
            for m in season:  # vegetation of the month before
                a, names = read_raster(cube_path(cube_dir, y, m - 1), grid)
                self.monthly[y * 100 + m] = np.c_[tuple(blocks.mean(a[names.index(n)]) for n in MONTHLY)]

    def frame(self, block: np.ndarray, day: np.ndarray) -> pd.DataFrame:
        """`day` is a position in `self.days`."""
        d = self.days[day]
        df = pd.DataFrame({"block": block, "day": day, "year": d.year, "month": d.month, "doy": d.dayofyear,
                           "weekday": d.dayofweek})  # 0 = Monday
        for k, a in self.wx.items():
            df[k] = a[day, self.cell[block]]
        df["forest_cells"] = self.b.cells[block]
        for k in self.b.static:
            df[k] = self.b.static[k].to_numpy()[block]
        ym, out = (df["year"] * 100 + df["month"]).to_numpy(), np.empty((len(df), len(MONTHLY)))
        for k in np.unique(ym):
            out[ym == k] = self.monthly[k][block[ym == k]]
        df[MONTHLY] = out
        return df


def fire_block_days(fires: pd.DataFrame, blocks: Blocks, grid: Grid, days: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """One row per (block, day) with a forest fire start: n_hotspots = the largest fire that started there."""
    r, c = grid.rowcol_from_id(fires["cell_id"].to_numpy())
    f = pd.DataFrame({
        "block": blocks.index[r // blocks.size, c // blocks.size],
        "day": days.get_indexer(danger_day(fires["start"], cfg["night_shift_h"])),
        "n_hotspots": fires["n_hotspots"].to_numpy(),
    })
    if (f[["block", "day"]] < 0).any().any():
        raise ValueError("fire outside the forest blocks or the weather record")
    return f.groupby(["block", "day"], as_index=False)["n_hotspots"].max()


def when_auc(score: np.ndarray, is_fire: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Per fire: share of the other days of its block-month with a lower score (ties count half).
    `group` numbers the fires; each group holds one fire day and its comparison days."""
    out = []
    for i in pd.Series(np.arange(len(group))).groupby(group).indices.values():
        s, o = score[i][is_fire[i]], score[i][~is_fire[i]]
        out.append(np.mean((o < s) + 0.5 * (o == s)))
    return np.array(out)


def additive_model() -> object:
    """Fire history x forest area x smooth FWI effect x smooth season (the structure of Firelihood, without its
    Bayesian spatial field)."""
    return make_pipeline(
        ColumnTransformer([
            ("log", StandardScaler(), ["log_history", "log_forest"]),
            ("fwi", SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"), ["fwi"]),
            ("doy", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["doy"]),
        ]),
        LogisticRegression(C=1.0, max_iter=2000),
    )


def benchmark_models(cfg: dict) -> dict[str, object]:
    """Candidate models of the benchmark (D-049), parameters fixed in configs/danger.yaml before the run.
    Logistic regression and the neural network need no missing value: medians of the training years fill them."""
    b, seed = cfg["benchmark"], cfg["seed"]
    return {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(**b["logistic"], random_state=seed)),
        "rf": RandomForestClassifier(**b["rf"], random_state=seed, n_jobs=4),
        "hgb": HistGradientBoostingClassifier(**b["hgb"], random_state=seed),
        "mlp": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(**{**b["mlp"], "hidden_layer_sizes": tuple(b["mlp"]["hidden_layer_sizes"])},
                                           random_state=seed)),
    }


def run(data: Daily, fires: pd.DataFrame, season: list[int], cfg: dict,
        bench: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scores per test year x scorer x metric, expected vs observed fires per year). `fires` from fire_block_days.
    With `bench`, the scorers are the references, XGBoost and the candidates of the benchmark (D-049)."""
    from xgboost import XGBClassifier

    rng, frac = np.random.default_rng(cfg["seed"]), cfg["nonfire_fraction"]
    y0, y1 = cfg["years"]
    use = np.flatnonzero((data.days.year >= y0) & (data.days.year <= y1) & data.days.month.isin(season))
    nb = len(data.b.cells)
    fires = fires[fires["day"].isin(use)].reset_index(drop=True)
    fire_year = data.days.year.to_numpy()[fires["day"]]
    fire_key = fires["block"].to_numpy() * 100000 + fires["day"].to_numpy()

    n = rng.binomial(nb * len(use), frac)
    neg = np.unique(rng.integers(0, nb, n) * 100000 + use[rng.integers(0, len(use), n)])
    neg = neg[~np.isin(neg, fire_key)]
    frac = len(neg) / (nb * len(use) - len(fire_key))  # share really kept, after removing duplicates
    # comparison days: the whole month of every fire at its block
    ym = (data.days.year * 100 + data.days.month).to_numpy()
    cmp_rows = []
    for g, (b, d) in enumerate(zip(fires["block"], fires["day"], strict=True)):
        k = np.flatnonzero(ym == ym[d])
        other = ~np.isin(b * 100000 + k, fire_key) | (k == d)
        cmp_rows.append(pd.DataFrame({"block": b, "day": k[other], "group": g, "is_fire": k[other] == d}))
    cmp_ = pd.concat(cmp_rows, ignore_index=True)

    def prepare(block, day):
        df = data.frame(np.asarray(block), np.asarray(day))
        h = fire_history(data.b.xy[fires["block"]], fire_year, data.b.xy[df["block"]], df["year"].to_numpy(),
                         cfg["density_bandwidth_m"])
        df["log_history"] = np.log(h + HISTORY_FLOOR)
        df["log_forest"] = np.log(df["forest_cells"])
        return df

    allf = pd.concat([prepare(fires["block"], fires["day"]).assign(label=1, w=1.0, big=fires["n_hotspots"].to_numpy()
                                                                   >= cfg["big_fire_hotspots"]),
                      prepare(neg // 100000, neg % 100000).assign(label=0, w=1 / frac, big=False)], ignore_index=True)
    comp = pd.concat([prepare(cmp_["block"], cmp_["day"]), cmp_[["group", "is_fire"]]], axis=1)
    bad = allf[["fwi", "log_forest"]].isna().any(axis=None)
    if bad:
        raise ValueError("missing weather in the samples")
    tree = ["doy", "log_forest", *WEATHER, *STATIC, *MONTHLY]
    rows, calib = [], []
    for ty in range(cfg["first_test_year"], y1 + 1):
        # the first year has no fire history, so it only serves as history
        tr, te = allf[(allf["year"] < ty) & (allf["year"] > y0)], allf[allf["year"] == ty]
        if tr["year"].max() >= ty or (te["year"] != ty).any():  # guard: training never sees the test year
            raise RuntimeError(f"test year {ty}: training reaches year {tr['year'].max()}")
        co = comp[comp["year"] == ty]
        past = fires[fire_year < ty]
        share = np.bincount(data.days.month.to_numpy()[past["day"]], minlength=13) / len(past)

        def clim(d, share=share):
            return np.exp(d["log_history"] + d["log_forest"]) * share[d["month"]]

        def fitted(model, cols, tr=tr):
            model.fit(tr[cols], tr["label"])

            def predict(d):
                p = model.predict_proba(d[cols])[:, 1].astype(float)
                return p * frac / (p * frac + 1 - p)  # undo the subsampling of non-fire block-days
            return predict

        scorers = {
            "climatology": clim,
            "fwi": lambda d: d["fwi"],
            "climatology_x_fwi": lambda d, clim=clim: clim(d) * d["fwi"],
            "additive": fitted(additive_model(), ["log_history", "log_forest", "fwi", "doy"]),
            "xgb_no_history": fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), tree),
            "xgb": fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), [*tree, "log_history"]),
        }
        if bench:  # same samples and years; the candidates use the predictors of the full XGBoost
            full = [*tree, "log_history"]
            scorers = {k: scorers[k] for k in ("climatology", "fwi", "xgb")}
            scorers |= {k: fitted(m, full) for k, m in benchmark_models(cfg).items()}
            for k, extra in (("xgb_windows", WINDOWS), ("xgb_weekday", ["weekday"])):
                scorers[k] = fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), [*full, *extra])
        runs = [("full", name, fn) for name, fn in scorers.items()]
        # ablation (same parameters): XGBoost without each named group of predictors, compared with the full XGBoost
        runs += [(f"no_{g}", "xgb", fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4),
                                           [c for c in [*tree, "log_history"] if c not in gone]))
                 for g, gone in cfg.get("drop_groups", {}).items() if not bench]
        y, w, day = (te[k].to_numpy() for k in ("label", "w", "day"))
        for variant, name, fn in runs:
            p, pc = np.asarray(fn(te), float), np.asarray(fn(co), float)
            per = when_auc(pc, co["is_fire"].to_numpy(), co["group"].to_numpy())
            big = fires["n_hotspots"].to_numpy()[np.sort(co["group"].unique())] >= cfg["big_fire_hotspots"]
            keep = (y == 0) | te["big"].to_numpy()
            ms = {
                "roc_auc": roc_auc_score(y, p, sample_weight=w), "where_auc": within_month_auc(y, p, w, day),
                "when_auc": per.mean(), "capture_top1": capture_at_top(y, p, w, 0.01),
                "capture_top5": capture_at_top(y, p, w, 0.05),
                "roc_auc_big": roc_auc_score(y[keep], p[keep], sample_weight=w[keep]) if big.any() else np.nan,
                "when_auc_big": per[big].mean() if big.any() else np.nan,
            }
            rows += [{"test_year": ty, "n_fire": int(y.sum()), "n_big": int(big.sum()), "variant": variant,
                      "scorer": name, "metric": k, "value": float(v)} for k, v in ms.items()]
            if variant == "full" and name in ("additive", "xgb", "xgb_no_history") and not bench:
                calib.append({"test_year": ty, "scorer": name, "observed": int(y.sum()),
                              "expected": float((p * w).sum())})
        log.info("daily %d (%d fires, %d big): %s", ty, int(y.sum()), int(big.sum()),
                 {f"{r['scorer']}/{r['variant']}": round(r["value"], 3) for r in rows
                  if r["test_year"] == ty and r["metric"] == "roc_auc"})
    return pd.DataFrame(rows), pd.DataFrame(calib)
