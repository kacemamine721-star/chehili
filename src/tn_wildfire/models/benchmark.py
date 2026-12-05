"""Extra model families, benchmarked on exactly the same samples, features and split as the course models.

Default (untuned) settings, so the comparison is about model families, not tuning effort. Leave-one-year-out
AUC on 2020-2023 is reported next to the test score; the test set is used once per model.
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tn_wildfire.models.evaluate import evaluate
from tn_wildfire.models.train import loyo_oof

log = logging.getLogger(__name__)


def benchmark_models(seed: int) -> dict[str, Pipeline]:
    from lightgbm import LGBMClassifier

    imp = ("impute", SimpleImputer(strategy="median"))
    return {
        "logistic": Pipeline([imp, ("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]),
        "extratrees": Pipeline(
            [
                imp,
                (
                    "clf",
                    ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1),
                ),
            ]
        ),
        "histgb": Pipeline([imp, ("clf", HistGradientBoostingClassifier(random_state=seed))]),
        "lightgbm": Pipeline(
            [
                imp,
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=15,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        random_state=seed,
                        verbose=-1,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            [imp, ("scale", StandardScaler()), ("clf", SVC(probability=True, random_state=seed))]
        ),
    }


def run(df: pd.DataFrame, feats: list[str], cfg: dict) -> dict:
    seed, ev, s = cfg["seed"], cfg["evaluation"], cfg["split"]
    tr = df[df["year"].isin(s["train_years"])]
    te = df[df["year"].isin(s["test_years"])]
    ext = df[df["year"].isin(s["external_years"])]
    out = {}
    for name, model in benchmark_models(seed).items():
        oof = loyo_oof(model, tr[feats], tr["label"].to_numpy(), tr["year"].to_numpy())
        model.fit(tr[feats], tr["label"])
        p = model.predict_proba(te[feats])[:, 1]
        r = {
            "loyo_oof_auc": float(roc_auc_score(tr["label"], oof)),
            "test_t050": evaluate(te["label"].to_numpy(), p, ev["threshold"], ev["bootstrap"], seed),
        }
        if len(ext) and ext["label"].nunique() == 2:
            pe = model.predict_proba(ext[feats])[:, 1]
            r["external"] = evaluate(ext["label"].to_numpy(), pe, ev["threshold"], ev["bootstrap"], seed)
        log.info("%s: LOYO %.3f, test AUC %.3f", name, r["loyo_oof_auc"], r["test_t050"]["roc_auc"])
        out[name] = r
    return out


def table(bench: dict, main: dict) -> pd.DataFrame:
    """Benchmark + the three tuned course models, sorted by test AUC."""
    rows = []

    def row(label, kind, loyo, m, e):
        lo, hi = m["ci95"]["roc_auc"]
        rows.append(
            {
                "model": label,
                "kind": kind,
                "LOYO AUC (train)": round(loyo, 3),
                "test AUC": round(m["roc_auc"], 3),
                "test 95% CI": f"{lo:.3f}-{hi:.3f}",
                "test PR-AUC": round(m["pr_auc"], 3),
                "test F1@0.5": round(m["f1"], 3),
                "2026 AUC": None if e is None else round(e["roc_auc"], 3),
            }
        )

    for n, label in {"rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP (ANN)"}.items():
        mm = main["models"][n]["tuned"]
        row(
            label, "course (tuned)", mm["loyo_oof_auc"], mm["test_t050"], main.get("external_2026", {}).get(n)
        )
    for n, r in bench.items():
        row(n, "benchmark (default)", r["loyo_oof_auc"], r["test_t050"], r.get("external"))
    return pd.DataFrame(rows).sort_values("test AUC", ascending=False).reset_index(drop=True)
