"""Monte Carlo sensitivity analysis with frozen test sets and paired differences.

Why (D-013): the initial baseline analysis drew one sample per variant and rebuilt the TEST non-fire samples with each
variant, so a wide buffer made the test easier (AUC 0.97 at 5 km) rather than the model better, and the
differences carried no uncertainty.

Design:
- the factor under study changes the TRAINING samples only; every variant is scored on the same frozen test
  sets (the 1:2 / 1 km case-control test of the protocol and the population of all forest cell-months);
- each variant is refitted on `n_seeds` independent draws of the training non-fire samples;
- per seed one stratified bootstrap resample of each test set is drawn and shared by all variants, so
  `variant - reference` is a paired difference whose spread over seeds combines both sources of
  variation (training sample draw and test sample);
- reported: mean over seeds, 95 % interval of the bootstrapped values, the paired difference to the
  reference level with its 95 % interval, and the share of seeds where the variant is better.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tn_wildfire.models.evaluate import capture_at_top, within_month_auc
from tn_wildfire.models.train import make_model

log = logging.getLogger(__name__)

BuildTrain = Callable[[str, Any, int], tuple[pd.DataFrame, list[str], tuple]]


def _metrics(test: pd.DataFrame, p: np.ndarray, idx: np.ndarray | None = None) -> dict[str, float]:
    t = test if idx is None else test.iloc[idx]
    q = p if idx is None else p[idx]
    y = t["label"].to_numpy()
    if "weight" not in t:
        return {"roc_auc": roc_auc_score(y, q), "pr_auc": average_precision_score(y, q)}
    w = t["weight"].to_numpy()
    period = (t["year"] * 100 + t["month"]).to_numpy()
    return {
        "roc_auc": roc_auc_score(y, q, sample_weight=w),
        "pr_auc": average_precision_score(y, q, sample_weight=w),
        "within_month_auc": within_month_auc(y, q, w, period),
        "capture_top10": capture_at_top(y, q, w, 0.1),
    }


def _boot_index(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def run(
    build_train: BuildTrain,
    variants: dict[str, list],
    reference: dict[str, Any],
    tests: dict[str, pd.DataFrame],
    models: list[str],
    model_params: dict[str, dict],
    n_seeds: int,
    seed: int,
) -> pd.DataFrame:
    """One row per (seed, factor, level, model, test, metric) with the value on the full test set and on
    the seed's bootstrap resample. `build_train(factor, level, seed)` returns (training frame, features,
    cache key); variants with the same key and features share fitted predictions."""
    rows = []
    for s in range(n_seeds):
        rng = np.random.default_rng([seed, s])
        boot = {k: _boot_index(t["label"].to_numpy(), rng) for k, t in tests.items()}
        cache: dict[tuple, dict] = {}
        for factor, levels in variants.items():
            for level in levels:
                tr, feats, key = build_train(factor, level, seed + s)
                for name in models:
                    ck = (key, tuple(feats), name)
                    if ck not in cache:
                        m = make_model(name, seed + s, model_params[name])
                        m.fit(tr[feats], tr["label"])
                        cache[ck] = {}
                        for tname, t in tests.items():
                            p = m.predict_proba(t[feats])[:, 1]
                            cache[ck][tname] = (_metrics(t, p), _metrics(t, p, boot[tname]))
                    for tname, (full, bt) in cache[ck].items():
                        for metric, v in full.items():
                            rows.append(
                                {
                                    "seed": s,
                                    "factor": factor,
                                    "level": str(level),
                                    "is_reference": level == reference[factor],
                                    "model": name,
                                    "test": tname,
                                    "metric": metric,
                                    "value": v,
                                    "value_boot": bt[metric],
                                }
                            )
        log.info("sensitivity seed %d/%d done (%d fitted variants)", s + 1, n_seeds, len(cache))
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean, 95 % interval, paired difference to the reference level (mean, 95 % interval, P(better))."""
    keys = ["factor", "model", "test", "metric"]
    ref = runs[runs["is_reference"]].set_index([*keys, "seed"])[["value", "value_boot"]]
    ref = ref.rename(columns={"value": "ref", "value_boot": "ref_boot"})
    r = runs.join(ref, on=[*keys, "seed"])
    r["delta"] = r["value"] - r["ref"]
    r["delta_boot"] = r["value_boot"] - r["ref_boot"]

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "mean": g["value"].mean(),
                "lo": g["value_boot"].quantile(0.025),
                "hi": g["value_boot"].quantile(0.975),
                "delta": g["delta"].mean(),
                "delta_lo": g["delta_boot"].quantile(0.025),
                "delta_hi": g["delta_boot"].quantile(0.975),
                "p_better": (g["delta_boot"] > 0).mean(),
                "n_seeds": g["seed"].nunique(),
                "is_reference": bool(g["is_reference"].iloc[0]),
            }
        )

    out = r.groupby([*keys, "level"], sort=False).apply(agg, include_groups=False).reset_index()
    out["significant"] = ~out["is_reference"] & ((out["delta_lo"] > 0) | (out["delta_hi"] < 0))
    return out
