"""Chehili daily baseline: gives back the scores of `reference_scores.zip` from the files of this folder only.

    pip install numpy pandas pyarrow scipy scikit-learn xgboost
    python baseline.py            # every test year, 2016 to 2025
    python baseline.py 2024       # one test year

To test your own model, add it to `models()` and compare it with the others in the same years.
Each test year is predicted from earlier years only. The rows of 2026 are never opened: keep them for the very end.
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBClassifier

LAST_YEAR = 2025


# ---------------------------------------------------------------- scores
def capture(y, p, w, share):
    """Share of the fires found in the `share` of all block-days with the highest danger."""
    order = np.argsort(-p, kind="stable")
    top = order[np.cumsum(w[order]) / w.sum() <= share]
    return y[top].sum() / y.sum()


def where_auc(y, p, w, day):
    """Is the right PLACE picked? AUC among the blocks of the same day, averaged over the fires."""
    auc, n = [], []
    for d in np.unique(day[y == 1]):
        s = day == d
        if y[s].sum() < s.sum():
            auc.append(roc_auc_score(y[s], p[s], sample_weight=w[s]))
            n.append(y[s].sum())
    return np.average(auc, weights=n)


def when_auc(p, is_fire, fire_no):
    """Is the right DAY picked? For each fire, share of the other days of its month, same block, with a lower danger."""
    out = []
    for i in pd.Series(np.arange(len(p))).groupby(fire_no).indices.values():
        fire, other = p[i][is_fire[i]], p[i][~is_fire[i]]
        out.append(np.mean((other < fire) + 0.5 * (other == fire)))
    return np.array(out)


def scores(predict, test, months, big):
    """Every score of `daily_years.csv`. A big fire has `big` detections or more; `_big` scores leave the others out."""
    y, w, p = test["label"].to_numpy(), test["weight"].to_numpy(), np.asarray(predict(test), float)
    when = when_auc(np.asarray(predict(months), float), months["is_fire"].to_numpy(), months["fire_no"].to_numpy())
    is_big = (test["n_detections"].fillna(0) >= big).to_numpy()
    keep, big_fire = (y == 0) | is_big, is_big[y == 1]  # the fires of both tables are in the same order
    return {
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "where_auc": where_auc(y, p, w, test["date"].to_numpy()),
        "when_auc": when.mean(),
        "capture_top1": capture(y, p, w, 0.01),
        "capture_top5": capture(y, p, w, 0.05),
        "roc_auc_big": roc_auc_score(y[keep], p[keep], sample_weight=w[keep]) if big_fire.any() else np.nan,
        "when_auc_big": when[big_fire].mean() if big_fire.any() else np.nan,
    }


# ---------------------------------------------------------------- models
def models(train, past_months, fwi_rank, cfg):
    """Name -> function that gives the danger of any rows. The fits do NOT use `weight`: only the scores do."""
    fires = past_months[past_months["is_fire"]]
    share = np.bincount(fires["date"].dt.month, minlength=13) / len(fires)  # share of the past fires in each month

    def climatology(d):  # fire history x forest area x month
        return np.exp(d["log_history"] + d["log_forest"]) * share[d["date"].dt.month]

    def fit(model, cols):
        model.fit(train[cols], train["label"])
        return lambda d: model.predict_proba(d[cols])[:, 1].astype(float)

    additive = make_pipeline(
        ColumnTransformer([
            ("log", StandardScaler(), ["log_history", "log_forest"]),
            ("fwi", SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"), ["fwi"]),
            ("doy", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["doy"]),
        ]),
        LogisticRegression(C=1.0, max_iter=2000),
    )
    columns = cfg["xgb_columns"]
    found = {
        "climatology": climatology,
        "fwi": lambda d: d["fwi"],
        "fwi_pct": fwi_rank,
        "climatology_x_fwi": lambda d: climatology(d) * d["fwi"],
        "additive": fit(additive, ["log_history", "log_forest", "fwi", "doy"]),
        "xgb_no_history": fit(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"]),
                              [c for c in columns if c != "log_history"]),
        "xgb": fit(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"]), columns),
    }
    share_drawn = 1 / train.loc[train["label"] == 0, "weight"].iloc[0]  # days without fire are a sample: undone below

    def logit(p):
        return np.log(p * share_drawn / (1 - p))

    # the model we keep: mean of the logits of the two, equal weights
    found["blend"] = lambda d: (logit(found["xgb"](d)) + logit(found["additive"](d))) / 2
    return found


def load_weather(folder, season):
    """FWI of the season days, one column per ERA5-Land cell, and the cells (longitude, latitude)."""
    parts = []
    with zipfile.ZipFile(folder / "fire_weather_daily.zip") as z:
        for name in sorted(z.namelist()):
            if int(name[-12:-8]) <= LAST_YEAR:
                d = pd.read_parquet(io.BytesIO(z.read(name)), columns=["date", "latitude", "longitude", "fwi"])
                parts.append(d[d["date"].dt.month.isin(season)])
    return pd.concat(parts).pivot(index="date", columns=["longitude", "latitude"], values="fwi").dropna(axis=1)


def fwi_ranker(weather, first_year, test_year):
    """FWI as its rank (0 to 1) among the season days from `first_year` to the year before, at the nearest cell."""
    past = weather[(weather.index.year >= first_year) & (weather.index.year < test_year)].to_numpy()
    lon, lat = (np.array(weather.columns.get_level_values(k), float) for k in (0, 1))
    k = np.cos(np.deg2rad(36))  # a degree of longitude is shorter than a degree of latitude
    tree = cKDTree(np.c_[lon * k, lat])

    def rank(d):
        cell, v = tree.query(np.c_[d["longitude"] * k, d["latitude"]])[1], d["fwi"].to_numpy()
        out = np.empty(len(d))
        for c in np.unique(cell):
            s, a = cell == c, np.sort(past[:, c])
            out[s] = (np.searchsorted(a, v[s], "left") + np.searchsorted(a, v[s], "right")) / 2 / len(a)
        return out

    return rank


def run(folder, years=None):
    folder = Path(folder)
    cfg = json.loads((folder / "baseline.json").read_text(encoding="utf-8"))
    before_2026 = [("date", "<", pd.Timestamp(LAST_YEAR + 1, 1, 1))]
    samples = pd.read_parquet(folder / "daily_samples.parquet", filters=before_2026)
    months = pd.read_parquet(folder / "daily_fire_months.parquet", filters=before_2026)
    weather = load_weather(folder, cfg["season_months"])
    year, month_year, rows = samples["date"].dt.year, months["date"].dt.year, []
    first = year.min()  # this year has no fire history: never used to fit
    for y in years or range(cfg["first_test_year"], LAST_YEAR + 1):
        if y > LAST_YEAR:
            raise SystemExit("2026 is not scored here: keep it for the very end")
        found = models(samples[(year < y) & (year > first)], months[month_year < y], fwi_ranker(weather, first, y), cfg)
        for name, predict in found.items():
            s = scores(predict, samples[year == y], months[month_year == y], cfg["big_fire_detections"])
            rows += [{"test_year": y, "scorer": name, "metric": metric, "value": value} for metric, value in s.items()]
        print(f"{y} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    result = run(here, [int(a) for a in sys.argv[1:]])
    with zipfile.ZipFile(here / "reference_scores.zip") as z:
        reference = pd.read_csv(z.open("daily_years.csv"))
    reference = reference[reference["variant"] == "full"].drop(columns="variant")
    both = result.merge(reference, on=["test_year", "scorer", "metric"], suffixes=("", "_reference"))
    result.to_csv("baseline_scores.csv", index=False)
    print(both.groupby(["metric", "scorer"])[["value", "value_reference"]].mean().round(3).to_string())
    print(f"Largest difference with reference_scores.zip: {(both['value'] - both['value_reference']).abs().max():.4f}")
