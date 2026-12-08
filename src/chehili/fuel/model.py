"""Vegetation classifier: features at the label points, test on whole map squares, references to beat."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

EMBEDDING = [f"A{i:02d}" for i in range(64)]
PLACE = ["x", "y", "elevation"]
SITE = ["worldcover", "canopy_m", "elevation"]


def feature_image(cfg: dict, year: int):
    """Earth Engine image: 64 embedding bands of `year`, WorldCover 2021, canopy height (m), elevation (m)."""
    import ee

    emb = ee.ImageCollection(cfg["embedding"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01").mosaic()
    return ee.Image.cat(
        emb.select(EMBEDDING), ee.Image(cfg["worldcover"]).select([0], ["worldcover"]),
        ee.Image(cfg["canopy_height"]).select([0], ["canopy_m"]),
        ee.ImageCollection(cfg["dem"]).select("DEM").mosaic().rename("elevation"),
    )


def sample(image, points, chunk: int = 400, workers: int = 6) -> pd.DataFrame:
    """Pixel values at `points` (GeoSeries), same index. Only coordinates are sent. Masked points have no row."""
    import ee

    ll = points.to_crs(4326)

    def job(part):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([q.x, q.y]), {"i": int(i)}) for i, q in part.items()])
        got = image.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=10, tileScale=4)
        return [f["properties"] for f in got.getInfo()["features"]]

    parts = [ll.iloc[k:k + chunk] for k in range(0, len(ll), chunk)]
    with ThreadPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(job, parts) for r in part]
    return pd.DataFrame(rows).set_index("i").reindex(columns=[*EMBEDDING, *SITE])


def blocks(x: np.ndarray, y: np.ndarray, size: float) -> np.ndarray:
    """Number of the map square of `size` metres that holds each point."""
    return np.unique(np.c_[x // size, y // size], axis=0, return_inverse=True)[1].ravel()


def models(seed: int) -> dict:
    """Name -> (columns, classifier). `place` knows only where a point is: the reference to beat."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def rf():
        return RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=seed)

    return {
        "chance": (PLACE, DummyClassifier(strategy="stratified", random_state=seed)),
        "place": (PLACE, rf()),
        "embedding_linear": (EMBEDDING, make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))),
        "embedding_forest": (EMBEDDING, rf()),
        "embedding_height_forest": ([*EMBEDDING, "canopy_m", "elevation"], rf()),
    }


def cross_validate(d: pd.DataFrame, folds: int, block_m: float, seed: int) -> dict[str, np.ndarray]:
    """Prediction of every point by models that never saw its map square."""
    from sklearn.model_selection import GroupKFold

    g = blocks(d["x"].to_numpy(), d["y"].to_numpy(), block_m)
    out = {}
    for name, (cols, clf) in models(seed).items():
        p = np.empty(len(d), dtype=object)
        for tr, te in GroupKFold(folds, shuffle=True, random_state=seed).split(d, groups=g):
            p[te] = clf.fit(d.iloc[tr][cols], d["veg"].iloc[tr]).predict(d.iloc[te][cols])
        out[name] = p
    return out


def linear_weights(clf) -> tuple[np.ndarray, np.ndarray]:
    """(class x band weights, class offsets) of a fitted `embedding_linear` model, for unscaled bands."""
    sc, lr = clf[0], clf[-1]
    w = lr.coef_ / sc.scale_
    return w, lr.intercept_ - w @ sc.mean_


def map_image(cfg: dict, year: int, w: np.ndarray, b: np.ndarray, codes: list[int]):
    """Earth Engine image: `veg` (code of the most likely class) and `sure` (its probability, %). Cropland, built-up
    land, water and wetland come from WorldCover 2021 as 100 + its code, with `sure` 0. No label leaves the computer."""
    import ee

    x = feature_image(cfg, year)
    emb, wc = x.select(EMBEDDING), x.select("worldcover")
    score = ee.Image.cat([emb.multiply(ee.Image.constant(wi.tolist())).reduce(ee.Reducer.sum()).add(float(bi))
                          for wi, bi in zip(w, b, strict=True)])
    top = score.reduce(ee.Reducer.max())
    sure = ee.Image(1).divide(score.subtract(top).exp().reduce(ee.Reducer.sum())).multiply(100)
    best = score.toArray().arrayArgmax().arrayGet(0)
    veg = best.remap(list(range(len(codes))), codes)
    other = wc.remap([40, 50, 80, 90, 95], [1] * 5, 0).eq(1)
    return ee.Image.cat(veg.where(other, wc.add(100)).rename("veg"), sure.where(other, 0).rename("sure")).toFloat()
