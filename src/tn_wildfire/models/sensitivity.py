"""Sensitivity analyses asked by the brief: non-fire buffer distance, fire:non-fire ratio, and LST in or out.

All runs use the baseline model settings (paper settings) and the screened feature list of the main run, so
only the factor under study changes. Each variant rebuilds the non-fire samples (training and test), which is
the point of the analysis: the reported AUC/F1 reflect both the training data and the test population.
"""

from __future__ import annotations

import logging

import pandas as pd

from tn_wildfire.models.evaluate import point_metrics
from tn_wildfire.models.train import MODEL_NAMES, make_model

log = logging.getLogger(__name__)


def score(df: pd.DataFrame, feats: list[str], cfg: dict) -> dict[str, dict]:
    """Baseline RF / XGBoost / MLP: fit on training years, score the test years (threshold from config)."""
    s, seed = cfg["split"], cfg["seed"]
    tr, te = df[df["year"].isin(s["train_years"])], df[df["year"].isin(s["test_years"])]
    out = {}
    for name in MODEL_NAMES:
        m = make_model(name, seed, cfg["baseline_models"][name])
        m.fit(tr[feats], tr["label"])
        p = m.predict_proba(te[feats])[:, 1]
        r = point_metrics(te["label"].to_numpy(), p, cfg["evaluation"]["threshold"])
        out[name] = {k: r[k] for k in ["roc_auc", "pr_auc", "f1", "precision", "recall"]}
        out[name]["n_train"], out[name]["n_test"] = int(len(tr)), int(len(te))
    return out


def table(res: dict, factor: str) -> pd.DataFrame:
    rows = []
    for level, by_model in res[factor].items():
        for name, r in by_model.items():
            rows.append({factor: level, "model": name, **{k: round(v, 3) for k, v in r.items()}})
    return pd.DataFrame(rows)
