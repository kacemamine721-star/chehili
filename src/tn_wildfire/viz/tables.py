"""Result tables built only from the metrics files the pipeline wrote (outputs/metrics/*.json)."""

from __future__ import annotations

import pandas as pd

MODELS = {"rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP (ANN)"}
GOVS = {1: "Jendouba", 2: "Beja", 3: "Le Kef", 4: "Siliana", 5: "Bizerte"}


def _ci(m: dict, k: str) -> str:
    lo, hi = m["ci95"][k]
    return f"{m[k]:.3f} [{lo:.3f}-{hi:.3f}]"


def samples(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(metrics["n"]).T.rename_axis("split").reset_index()


def model_comparison(metrics: dict, threshold_key: str = "test_t050") -> pd.DataFrame:
    rows = []
    for name, label in MODELS.items():
        for stage in ["baseline", "tuned"]:
            m = metrics["models"][name][stage][threshold_key]
            rows.append(
                {
                    "model": label,
                    "stage": stage,
                    "ROC-AUC [95% CI]": _ci(m, "roc_auc"),
                    "PR-AUC": round(m["pr_auc"], 3),
                    "F1": round(m["f1"], 3),
                    "precision": round(m["precision"], 3),
                    "recall": round(m["recall"], 3),
                    "Brier": round(m["brier"], 3),
                    "threshold": round(m["threshold"], 3),
                    "LOYO AUC (train)": round(metrics["models"][name][stage]["loyo_oof_auc"], 3),
                }
            )
    ref = metrics["reference"]
    for key, label in [
        ("month_only", "Month only"),
        ("weather_only_rf", "Weather only (RF)"),
        ("random", "Random"),
    ]:
        m = ref[key]
        rows.append(
            {
                "model": label,
                "stage": "reference",
                "ROC-AUC [95% CI]": _ci(m, "roc_auc"),
                "PR-AUC": round(m["pr_auc"], 3),
                "F1": round(m["f1"], 3),
                "precision": round(m["precision"], 3),
                "recall": round(m["recall"], 3),
                "Brier": round(m["brier"], 3),
                "threshold": 0.5,
                "LOYO AUC (train)": None,
            }
        )
    return pd.DataFrame(rows)


def tuned_params(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": MODELS[n],
                **metrics["models"][n]["tuned_params"],
                "LOYO CV AUC": round(metrics["models"][n]["tuning_loyo_auc"], 3),
            }
            for n in MODELS
        ]
    )


def importance(metrics: dict, top: int = 10) -> pd.DataFrame:
    cols = {}
    for n, label in MODELS.items():
        imp = pd.DataFrame(metrics["models"][n]["permutation_importance"]).head(top)
        cols[label] = [f"{r.feature} ({r.mean:.3f})" for r in imp.itertuples()]
    return pd.DataFrame(cols, index=range(1, top + 1)).rename_axis("rank")


def static_vs_monthly(metrics: dict) -> pd.DataFrame:
    rows = []
    for n, label in MODELS.items():
        mo = metrics["models"][n]["tuned"]["test_t050"]
        st = metrics["static_model"]["models"][n]["test_t050"]
        rows.append(
            {
                "model": label,
                "monthly AUC": _ci(mo, "roc_auc"),
                "4-year average AUC": _ci(st, "roc_auc"),
                "monthly F1": round(mo["f1"], 3),
                "4-year average F1": round(st["f1"], 3),
            }
        )
    return pd.DataFrame(rows)


def spatial_block(metrics: dict) -> pd.DataFrame:
    rows = []
    for n, label in MODELS.items():
        sb = metrics["spatial_block"][n]
        for r in sb["per_gov"]:
            rows.append(
                {
                    "model": label,
                    "held-out governorate": GOVS.get(r["gov_id"], r["gov_id"]),
                    "AUC": round(r["roc_auc"], 3),
                    "F1": round(r["f1"], 3),
                    "n": r["n"],
                    "fires": r["n_pos"],
                }
            )
        rows.append(
            {
                "model": label,
                "held-out governorate": "pooled",
                "AUC": round(sb["pooled"]["roc_auc"], 3),
                "F1": round(sb["pooled"]["f1"], 3),
                "n": sb["pooled"]["n"],
                "fires": sb["pooled"]["n_pos"],
            }
        )
    return pd.DataFrame(rows)


def external(metrics: dict) -> pd.DataFrame | None:
    if "external_2026" not in metrics:
        return None
    return pd.DataFrame(
        [
            {
                "model": label,
                "ROC-AUC [95% CI]": _ci(metrics["external_2026"][n], "roc_auc"),
                "PR-AUC": round(metrics["external_2026"][n]["pr_auc"], 3),
                "F1": round(metrics["external_2026"][n]["f1"], 3),
                "n": metrics["external_2026"][n]["n"],
                "fires": metrics["external_2026"][n]["n_pos"],
            }
            for n, label in MODELS.items()
        ]
    )


def burned_area(maps_metrics: dict) -> pd.DataFrame:
    rows = []
    for year, prods in maps_metrics["seasons"].items():
        for product, d in prods.items():
            if product not in ("modis", "viirs"):
                continue
            for n, v in d.items():
                hi = sum(c["share_of_burned"] or 0 for c in v["per_class"] if c["class"] >= 4)
                rows.append(
                    {
                        "season": year,
                        "burned-area product": {"modis": "MCD64A1", "viirs": "VNP64A1"}[product],
                        "model": MODELS[n],
                        "burned forest cells": v["n_burned"],
                        "AUC": None if v["auc"] is None else round(v["auc"], 3),
                        "burned share in High+Very high": round(hi, 3),
                    }
                )
    return pd.DataFrame(rows)


def within_month_auc(preds: pd.DataFrame, min_fires: int = 3) -> pd.DataFrame:
    """ROC-AUC computed separately in each sample month (removes the seasonal signal), plus the
    fire-weighted mean. Months with fewer than `min_fires` fires are skipped."""
    from sklearn.metrics import roc_auc_score

    rows = []
    for col, label in [("p_rf", MODELS["rf"]), ("p_xgb", MODELS["xgb"]), ("p_mlp", MODELS["mlp"])]:
        per, w = {}, {}
        for m, g in preds.groupby("month"):
            if g["label"].nunique() == 2 and g["label"].sum() >= min_fires:
                per[int(m)] = roc_auc_score(g["label"], g[col])
                w[int(m)] = int(g["label"].sum())
        mean = sum(per[m] * w[m] for m in per) / sum(w.values())
        rows.append(
            {
                "model": label,
                **{f"month {m}": round(v, 3) for m, v in per.items()},
                "fire-weighted mean": round(mean, 3),
            }
        )
    return pd.DataFrame(rows)


def governorate_classes(maps_metrics: dict, year: int, model: str = "rf") -> pd.DataFrame:
    """Share of forest cells in each risk class, per governorate (season `year`)."""
    d = maps_metrics["seasons"][str(year)]["gov_classes"][model]
    labels = ["very low", "low", "moderate", "high", "very high"]
    rows = []
    for g, counts in d.items():
        tot = sum(counts)
        rows.append(
            {
                "governorate": GOVS.get(int(g), g),
                "forest cells": tot,
                **{f"{lab} (%)": round(100 * c / tot, 1) for lab, c in zip(labels, counts, strict=True)},
                "high + very high (%)": round(100 * (counts[3] + counts[4]) / tot, 1),
            }
        )
    return pd.DataFrame(rows)
