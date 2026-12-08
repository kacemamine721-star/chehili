"""Scores on every forest cell-month: ranking, ranking inside a month, share of fires in the top of the area."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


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
