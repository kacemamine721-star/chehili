"""Vegetation classifier: test on random places in map squares it never saw, and references to beat."""

from __future__ import annotations

import numpy as np
import pandas as pd

EMBEDDING = [f"A{i:02d}" for i in range(64)]
PLACE = ["x", "y", "elevation"]


def blocks(x: np.ndarray, y: np.ndarray, size: float) -> np.ndarray:
    """Number of the map square of `size` metres that holds each point."""
    return np.unique(np.c_[x // size, y // size], axis=0, return_inverse=True)[1].ravel()


def models(seed: int) -> dict:
    """Name -> (columns, classifier). `place` knows only where a point is: the reference to beat."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "place": (PLACE, RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", n_jobs=-1,
                                                random_state=seed)),
        "embedding_linear": (EMBEDDING, make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))),
    }


def area_shift(classes, veg: pd.Series, weight: float) -> np.ndarray:
    """What to add to the log-probability of each class so that common classes count more (`veg`: random places)."""
    share = veg.value_counts(normalize=True).reindex(classes)
    if share.isna().any():
        raise ValueError(f"no random place for {list(share.index[share.isna()])}")
    return weight * np.log(share.to_numpy())


def cross_validate(train: pd.DataFrame, test: pd.DataFrame, folds: int, block_m: float, weight: float,
                   seed: int) -> dict[str, np.ndarray]:
    """Class of every test place, by models and class areas that never saw its map square."""
    from sklearn.model_selection import GroupKFold

    g = blocks(np.r_[train["x"], test["x"]], np.r_[train["y"], test["y"]], block_m)
    gt, ge = g[:len(train)], g[len(train):]
    out = {}
    for name, (cols, clf) in models(seed).items():
        p = np.empty(len(test), dtype=object)
        for a, b in GroupKFold(folds, shuffle=True, random_state=seed).split(test, groups=ge):
            tr = train[~np.isin(gt, ge[b])]
            clf.fit(tr[cols].to_numpy(), tr["veg"])
            z = np.log(clf.predict_proba(test.iloc[b][cols].to_numpy()) + 1e-6)
            p[b] = clf.classes_[(z + area_shift(clf.classes_, test["veg"].iloc[a], weight)).argmax(axis=1)]
        out[name] = p
    return out


def linear_weights(clf) -> tuple[np.ndarray, np.ndarray]:
    """(class x band weights, class offsets) of a fitted `embedding_linear` model, for unscaled bands."""
    sc, lr = clf[0], clf[-1]
    w = lr.coef_ / sc.scale_
    return w, lr.intercept_ - w @ sc.mean_


def classify(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best class number and its probability (%) for pixels `x` (n x 64)."""
    z = x @ w.T.astype("float32") + b.astype("float32")
    best = z.argmax(axis=1)
    top = z[np.arange(len(z)), best]
    return best, 100 / np.exp(z - top[:, None]).sum(axis=1)
