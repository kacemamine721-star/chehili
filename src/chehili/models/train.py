"""Model factories (RF, XGBoost, MLP) and tuning by leave-one-year-out CV on the training years.

Imputation (median) and scaling (MLP only) live inside the sklearn Pipeline, so they are fitted on training
folds only. Nothing from test years ever reaches fitting, tuning, screening or threshold choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_NAMES = ["rf", "xgb", "mlp"]

PARAM_GRIDS = {
    "rf": {
        "clf__n_estimators": [300],
        "clf__max_depth": [None, 8, 16],
        "clf__min_samples_leaf": [1, 5, 10],
        "clf__max_features": ["sqrt", 0.5],
    },
    "xgb": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [3, 5],
        "clf__learning_rate": [0.03, 0.1],
        "clf__subsample": [0.7],
        "clf__colsample_bytree": [0.7, 1.0],
        "clf__min_child_weight": [1, 5],
    },
    "mlp": {
        "clf__hidden_layer_sizes": [(64, 32), (32, 16), (128, 64)],
        "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
        "clf__learning_rate_init": [1e-3],
    },
}


def make_model(name: str, seed: int, params: dict | None = None) -> Pipeline:
    """Baseline model from configs/model.yaml (`params`), as an imputing pipeline."""
    params = dict(params or {})
    steps: list = [("impute", SimpleImputer(strategy="median"))]
    if name == "rf":
        clf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    elif name == "xgb":
        clf = XGBClassifier(random_state=seed, n_jobs=-1, eval_metric="logloss", tree_method="hist", **params)
    elif name == "mlp":
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        params.setdefault("early_stopping", True)
        params.setdefault("n_iter_no_change", 20)
        clf = MLPClassifier(random_state=seed, **params)
        steps.append(("scale", StandardScaler()))
    else:
        raise ValueError(name)
    steps.append(("clf", clf))
    return Pipeline(steps)


def tune(
    name: str, x: pd.DataFrame, y: np.ndarray, years: np.ndarray, seed: int, base_params: dict | None = None,
    parallel: bool = False,
) -> tuple[Pipeline, dict, float]:
    """Grid search with leave-one-year-out CV (ROC-AUC). Returns (refitted best model, params, mean CV AUC).

    `parallel`: one process per grid fit with single-threaded models (same scores, much faster on small data).
    """
    model = make_model(name, seed, base_params)
    if parallel and name != "mlp":
        model.set_params(clf__n_jobs=1)
    gs = GridSearchCV(
        model,
        PARAM_GRIDS[name],
        scoring="roc_auc",
        cv=LeaveOneGroupOut(),
        n_jobs=-1 if parallel else 1,
        refit=True,
    )
    gs.fit(x, y, groups=years)
    return gs.best_estimator_, gs.best_params_, float(gs.best_score_)


def loyo_oof(model: Pipeline, x: pd.DataFrame, y: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities on the training years (leave one year out); used to choose thresholds."""
    return cross_val_predict(model, x, y, groups=years, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
