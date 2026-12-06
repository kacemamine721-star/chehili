"""Metrics with bootstrap confidence intervals, threshold choice, permutation importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)),
        "n_pos": int(y.sum()),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int, seed: int) -> dict:
    """95 % percentile CIs by resampling test samples with replacement (stratified by class)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keys = ["roc_auc", "pr_auc", "f1", "precision", "recall", "brier"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        m = point_metrics(y[idx], p[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float, n_boot: int, seed: int) -> dict:
    m = point_metrics(y, p, threshold)
    m["ci95"] = bootstrap_ci(y, p, threshold, n_boot, seed)
    m["no_skill_brier"] = float(y.mean() * (1 - y.mean()))
    return m


def capture_at_top(y: np.ndarray, p: np.ndarray, w: np.ndarray, share: float) -> float:
    """Share of fires among the `share` highest-scored cell-months (weighted population share)."""
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(w[order]) / w.sum()
    top = order[cum <= share]
    return float(y[top].sum() / max(y.sum(), 1))


def within_month_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray, period: np.ndarray) -> float | None:
    """AUC computed inside each period (e.g. year-month) and averaged with fire counts as weights.

    Every cell is compared only with cells of the same month, so the score measures WHERE the model puts
    the fires, not WHEN in the season (the month-only reference scores well on the pooled AUC).
    """
    vals, wts = [], []
    for k in np.unique(period):
        s = period == k
        if 0 < y[s].sum() < s.sum():
            vals.append(roc_auc_score(y[s], p[s], sample_weight=w[s]))
            wts.append(y[s].sum())
    return float(np.average(vals, weights=wts)) if vals else None


def population_metrics(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, period: np.ndarray, tops: list[float]
) -> dict:
    """Metrics on the population test set (all forest cell-months, non-fires subsampled and weighted)."""
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
        "pr_auc": float(average_precision_score(y, p, sample_weight=w)),
        "prevalence": float(np.sum(w * y) / np.sum(w)),
        "within_month_auc": within_month_auc(y, p, w, period),
        **{f"capture_top{int(round(s * 100))}": capture_at_top(y, p, w, s) for s in tops},
        "n_fire": int(y.sum()),
        "n_rows": int(len(y)),
    }


def population_bootstrap(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, period: np.ndarray, tops: list[float], n_boot: int, seed: int
) -> dict:
    """95 % percentile CIs of `population_metrics`, resampling fires and non-fires separately."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws: dict[str, list] = {}
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        m = population_metrics(y[idx], p[idx], w[idx], period[idx], tops)
        for k, v in m.items():
            if isinstance(v, float):
                draws.setdefault(k, []).append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def f1_optimal_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (to be computed on out-of-fold TRAINING predictions only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)[:-1]
    return float(thr[int(np.argmax(f1))])


def perm_importance(model, x: pd.DataFrame, y: np.ndarray, repeats: int, seed: int) -> pd.DataFrame:
    r = permutation_importance(model, x, y, scoring="roc_auc", n_repeats=repeats, random_state=seed, n_jobs=1)
    return (
        pd.DataFrame({"feature": x.columns, "mean": r.importances_mean, "std": r.importances_std})
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )
