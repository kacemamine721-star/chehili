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


def cross_validate_years(train: pd.DataFrame, test: pd.DataFrame, folds: int, block_m: float, weight: float,
                         seed: int, base_year: int) -> dict[tuple[str, int], np.ndarray]:
    """Class of every test place in every year, by the model of `base_year` only and by one model of all years (D-059).

    `train`, `test`: one row per point and year (columns point, year, x, y, veg and the embedding); the test places
    are split by 10 km squares as in `cross_validate`; training rows of every year in a held-out square are left out.
    Returns {(model, year): class of each place (ordered by test place number), NaN-free rows only}.
    """
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    places = test[test["year"] == base_year].set_index("point").sort_index()
    g = blocks(np.r_[train["x"], places["x"]], np.r_[train["y"], places["y"]], block_m)
    gt, ge = g[:len(train)], g[len(train):]
    _, proto = models(seed)["embedding_linear"]
    years = sorted(test["year"].unique())
    out = {(m, y): np.full(len(places), None, dtype=object) for m in ("model_base", "model_years") for y in years}
    for a, b in GroupKFold(folds, shuffle=True, random_state=seed).split(places, groups=ge):
        keep = ~np.isin(gt, ge[b])
        shift_from = places["veg"].iloc[a]
        for name, rows in {"model_base": keep & (train["year"] == base_year).to_numpy(), "model_years": keep}.items():
            tr = train[rows]
            clf = clone(proto).fit(tr[EMBEDDING].to_numpy(), tr["veg"])
            shift = area_shift(clf.classes_, shift_from, weight)
            for y in years:
                t = test[(test["year"] == y) & test["point"].isin(places.index[b])].set_index("point")
                pos = places.index.get_indexer(t.index)
                z = np.log(clf.predict_proba(t[EMBEDDING].to_numpy()) + 1e-6)
                out[(name, y)][pos] = clf.classes_[(z + shift).argmax(axis=1)]
    return out


CANOPY = ["eth", "meta_mean", "meta_tc2"]  # ETH 2020 height (m); Meta 1 m: mean height (m), share >= 2 m (D-061)
SIMPLE_FIRST = ["linear", "linear_canopy", "boosting", "boosting_canopy", "mlp", "mlp_canopy"]


def variants(seed: int) -> dict:
    """Name -> (columns, classifier) of the models compared in D-061, simplest first (`SIMPLE_FIRST`)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def linear():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))

    def boosting():
        return HistGradientBoostingClassifier(max_iter=300, random_state=seed)

    def mlp():
        # no early stopping: scikit-learn 1.7.2 fails on it with text classes; weight decay instead (D-061)
        return make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-2, max_iter=300, random_state=seed))

    out = {}
    for name, make in {"linear": linear, "boosting": boosting, "mlp": mlp}.items():
        out[name] = (EMBEDDING, make())
        out[f"{name}_canopy"] = (EMBEDDING + CANOPY, make())
    return {k: out[k] for k in SIMPLE_FIRST}


def fit_balanced(clf, x: np.ndarray, y: pd.Series):
    """Fit with every class weighing the same in total (as class_weight="balanced")."""
    from sklearn.pipeline import Pipeline
    from sklearn.utils.class_weight import compute_sample_weight

    w = compute_sample_weight("balanced", y)
    key = f"{clf.steps[-1][0]}__sample_weight" if isinstance(clf, Pipeline) else "sample_weight"
    return clf.fit(x, y, **{key: w})


def cross_validate_variants(train: pd.DataFrame, test: pd.DataFrame, specs: dict, target: str, folds: int,
                            block_m: float, weight: float, seed: int) -> dict[str, np.ndarray]:
    """Class (`target` column) of every test place by each model of `specs`, fitted without its 10 km square."""
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    g = blocks(np.r_[train["x"], test["x"]], np.r_[train["y"], test["y"]], block_m)
    gt, ge = g[:len(train)], g[len(train):]
    out = {k: np.empty(len(test), dtype=object) for k in specs}
    for a, b in GroupKFold(folds, shuffle=True, random_state=seed).split(test, groups=ge):
        tr = train[~np.isin(gt, ge[b])]
        for name, (cols, proto) in specs.items():
            clf = fit_balanced(clone(proto), tr[cols].to_numpy(), tr[target])
            z = np.log(clf.predict_proba(test.iloc[b][cols].to_numpy()) + 1e-6)
            out[name][b] = clf.classes_[(z + area_shift(clf.classes_, test[target].iloc[a], weight)).argmax(axis=1)]
    return out


def choose(scores: pd.Series, tie: float = 0.01) -> str:
    """Best model by score; within `tie` of the best, the simplest (order of `scores`, simplest first)."""
    return next(k for k, v in scores.items() if v >= scores.max() - tie)
