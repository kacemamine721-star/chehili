"""The Project 6 protocol end to end, on a sample table that already carries its predictors.

Outputs (all generated, nothing typed by hand): a metrics dict (-> outputs/metrics/*.json), prediction
tables (-> outputs/tables), fitted models (-> data/registry/<version>/).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from tn_wildfire.features.screening import screen
from tn_wildfire.models.evaluate import (
    evaluate,
    f1_optimal_threshold,
    perm_importance,
    population_bootstrap,
    population_metrics,
)
from tn_wildfire.models.train import MODEL_NAMES, PARAM_GRIDS, loyo_oof, make_model, tune

log = logging.getLogger(__name__)

WEATHER = [
    "t2m",
    "t2m_max",
    "rh",
    "vpd",
    "hotdry_days",
    "wind",
    "swvl1",
    "ssrd",
    "precip",
    "spi3",
    "rain_wet",
]


def _tuned_model(name: str, cfg: dict, tuned_params: dict, seed: int):
    """Fresh (unfitted) model with the baseline settings overridden by the tuned parameters."""
    m = make_model(name, seed, cfg["baseline_models"][name])
    m.set_params(
        **{f"clf__{k}": (tuple(v) if k == "hidden_layer_sizes" else v) for k, v in tuned_params.items()}
    )
    return m


def _split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    s = cfg["split"]
    return {
        "train": df[df["year"].isin(s["train_years"])],
        "test": df[df["year"].isin(s["test_years"])],
        "external": df[df["year"].isin(s["external_years"])],
    }


def _fit_eval(name, model, tr, te, feats, cfg, seed, threshold_oof=True):
    """Fit on train, evaluate on test at 0.5 and at the F1-optimal threshold chosen on LOYO OOF train preds."""
    ytr, yte = tr["label"].to_numpy(), te["label"].to_numpy()
    ev = cfg["evaluation"]
    res = {}
    if threshold_oof:
        oof = loyo_oof(model, tr[feats], ytr, tr["year"].to_numpy())
        thr = f1_optimal_threshold(ytr, oof)
        from sklearn.metrics import roc_auc_score

        res["loyo_oof_auc"] = float(roc_auc_score(ytr, oof))
    else:
        thr = None
    model.fit(tr[feats], ytr)
    p = model.predict_proba(te[feats])[:, 1]
    res["test_t050"] = evaluate(yte, p, ev["threshold"], ev["bootstrap"], seed)
    if thr is not None:
        res["test_tf1"] = evaluate(yte, p, thr, ev["bootstrap"], seed)
    log.info("%s: test AUC %.3f, F1@0.5 %.3f", name, res["test_t050"]["roc_auc"], res["test_t050"]["f1"])
    return model, p, res


def run(
    df: pd.DataFrame,
    candidate_features: list[str],
    cfg: dict,
    static_df: pd.DataFrame | None = None,
    populations: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Run the protocol. `static_df` = same samples with all-years-average predictors (question 4).

    `populations`: optional {name: population frame} (see `ForestPanel.population`), scored with the tuned
    models and the reference models fitted on the training samples.
    """
    seed = cfg["seed"]
    parts = _split(df, cfg)
    tr, te, ext = parts["train"], parts["test"], parts["external"]
    out: dict = {
        "n": {
            k: {"fire": int((v.label == 1).sum()), "nonfire": int((v.label == 0).sum())}
            for k, v in parts.items()
        }
    }

    # 1. correlation screening on training samples only
    feats, drops = screen(tr, candidate_features, cfg["screening"]["max_abs_r"])
    out["features_candidate"] = candidate_features
    out["features"] = feats
    out["screening_drops"] = drops
    out["corr_train"] = tr[candidate_features].corr().round(3).to_dict()

    preds = te[["cell_id", "year", "month", "label", "gov_id"]].copy()
    models: dict = {}

    # 2. baseline and tuned models
    out["models"] = {}
    for name in MODEL_NAMES:
        base = make_model(name, seed, cfg["baseline_models"][name])
        _, p_base, r_base = _fit_eval(f"{name}-baseline", base, tr, te, feats, cfg, seed)
        fixed = {
            k: v for k, v in cfg["baseline_models"][name].items() if f"clf__{k}" not in PARAM_GRIDS[name]
        }
        tuned, best, cv_auc = tune(
            name, tr[feats], tr["label"].to_numpy(), tr["year"].to_numpy(), seed, fixed
        )
        tuned, p_tuned, r_tuned = _fit_eval(f"{name}-tuned", tuned, tr, te, feats, cfg, seed)
        imp = perm_importance(
            tuned, te[feats], te["label"].to_numpy(), cfg["evaluation"]["permutation_repeats"], seed
        )
        out["models"][name] = {
            "baseline": r_base,
            "tuned": r_tuned,
            "tuned_params": {
                k.replace("clf__", ""): (list(v) if isinstance(v, tuple) else v) for k, v in best.items()
            },
            "tuning_loyo_auc": cv_auc,
            "permutation_importance": imp.to_dict(orient="records"),
        }
        preds[f"p_{name}_baseline"] = p_base
        preds[f"p_{name}"] = p_tuned
        models[name] = tuned

    # 3. reference baselines
    yte = te["label"].to_numpy()
    ev = cfg["evaluation"]
    month_model = Pipeline(
        [("oh", OneHotEncoder(handle_unknown="ignore")), ("lr", LogisticRegression(max_iter=1000))]
    )
    month_model.fit(tr[["month"]], tr["label"])
    p_month = month_model.predict_proba(te[["month"]])[:, 1]
    wfeats = [f for f in WEATHER if f in df.columns]
    wmodel = make_model("rf", seed, {"n_estimators": 300, "min_samples_leaf": 5})
    wmodel.fit(tr[wfeats], tr["label"])
    p_weather = wmodel.predict_proba(te[wfeats])[:, 1]
    p_random = np.random.default_rng(seed).random(len(te))
    out["reference"] = {
        "month_only": evaluate(yte, p_month, ev["threshold"], ev["bootstrap"], seed),
        "weather_only_rf": evaluate(yte, p_weather, ev["threshold"], ev["bootstrap"], seed),
        "random": evaluate(yte, p_random, ev["threshold"], ev["bootstrap"], seed),
        "weather_features": wfeats,
    }

    # 4. question 4: static model on all-years-average predictors (same samples, same split)
    if static_df is not None:
        sp = _split(static_df, cfg)
        sfeats = [f for f in feats if f in static_df.columns]
        out["static_model"] = {"features": sfeats, "models": {}}
        for name in MODEL_NAMES:
            m = _tuned_model(name, cfg, out["models"][name]["tuned_params"], seed)
            _, p, r = _fit_eval(f"{name}-static", m, sp["train"], sp["test"], sfeats, cfg, seed)
            out["static_model"]["models"][name] = r
            preds[f"p_{name}_static"] = p

    # 5. extension: spatial block validation, hold out each governorate (train years x other govs ->
    #    test years x held-out gov) - the hardest case
    out["spatial_block"] = {}
    for name in MODEL_NAMES:
        rows = []
        allp, ally = [], []
        for g in sorted(df["gov_id"].dropna().unique()):
            trg = tr[tr["gov_id"] != g]
            teg = te[te["gov_id"] == g]
            if teg["label"].nunique() < 2:
                continue
            m = _tuned_model(name, cfg, out["models"][name]["tuned_params"], seed)
            m.fit(trg[feats], trg["label"])
            p = m.predict_proba(teg[feats])[:, 1]
            r = evaluate(teg["label"].to_numpy(), p, ev["threshold"], 200, seed)
            rows.append(
                {"gov_id": int(g), "roc_auc": r["roc_auc"], "f1": r["f1"], "n": r["n"], "n_pos": r["n_pos"]}
            )
            allp.append(p)
            ally.append(teg["label"].to_numpy())
        pooled = evaluate(np.concatenate(ally), np.concatenate(allp), ev["threshold"], ev["bootstrap"], seed)
        out["spatial_block"][name] = {"per_gov": rows, "pooled": pooled}

    # 6. extension: unseen 2026 season with the models trained on 2020-2023
    if len(ext) and ext["label"].nunique() == 2:
        out["external_2026"] = {}
        for name in MODEL_NAMES:
            p = models[name].predict_proba(ext[feats])[:, 1]
            out["external_2026"][name] = evaluate(
                ext["label"].to_numpy(), p, ev["threshold"], ev["bootstrap"], seed
            )

    # 7. population test sets (v2): every forest cell-month of the test / external years
    if populations:
        tops = ev.get("top_shares", [0.05, 0.1, 0.2])
        nb = max(ev["bootstrap"] // 5, 50)
        scorers = {f"{n}_tuned": (models[n], feats) for n in MODEL_NAMES}
        scorers["weather_only_rf"] = (wmodel, wfeats)
        scorers["month_only"] = (month_model, ["month"])
        out["population"] = {}
        for pname, pop in populations.items():
            y, w = pop["label"].to_numpy(), pop["weight"].to_numpy()
            period = (pop["year"] * 100 + pop["month"]).to_numpy()
            res_p = {}
            for sname, (model, fl) in scorers.items():
                p = model.predict_proba(pop[fl])[:, 1]
                res_p[sname] = population_metrics(y, p, w, period, tops)
                res_p[sname]["ci95"] = population_bootstrap(y, p, w, period, tops, nb, seed)
            res_p["random"] = population_metrics(
                y, np.random.default_rng(seed).random(len(y)), w, period, tops
            )
            out["population"][pname] = res_p
            log.info(
                "population %s: %s",
                pname,
                {k: round(v["roc_auc"], 3) for k, v in res_p.items()},
            )

    out["_models"] = models  # removed before JSON serialisation
    out["_preds_test"] = preds
    return out
