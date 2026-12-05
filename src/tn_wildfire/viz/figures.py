"""Report figures (Project 6, Figs 1-6). Text >= 12 pt, colour-blind-safe palettes, maps with scale bar and
north arrow. Every figure is drawn from files the pipeline wrote; nothing is typed in by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.metrics import roc_curve

from tn_wildfire.geo.grid import Grid

mpl.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "savefig.dpi": 300,
        "figure.dpi": 100,
    }
)

# Okabe-Ito (colour-blind safe)
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
MODEL_LABEL = {"rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP (ANN)"}
MODEL_COLOR = {"rf": OKABE[0], "xgb": OKABE[1], "mlp": OKABE[2]}


def _land(ax, govs, grid: Grid) -> None:
    """Governorates as light-grey land under the raster layers (non-forest land shows grey, no grid rectangle)."""
    govs.to_crs(grid.crs).plot(ax=ax, color="#e6e6e6", edgecolor="none", zorder=0)


def _map_decor(ax, grid: Grid, govs=None, margin_m: float = 3000.0) -> None:
    """Scale bar, north arrow, no frame; zoom to the governorates (not to the computation grid)."""
    from matplotlib_scalebar.scalebar import ScaleBar

    ax.add_artist(
        ScaleBar(1.0, units="m", location="lower left", box_alpha=0.8, font_properties={"size": 12})
    )
    ax.annotate(
        "N",
        xy=(0.94, 0.62),
        xytext=(0.94, 0.50),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        arrowprops={"facecolor": "black", "width": 4, "headwidth": 12},
    )
    if govs is not None:
        # zoom on the mainland: polygons under 50 km2 (La Galite islands, Bizerte) would leave a blank band
        parts = govs.to_crs(grid.crs).explode(index_parts=False)
        x0, y0, x1, y1 = parts[parts.area > 50e6].total_bounds
        ax.set_xlim(x0 - margin_m, x1 + margin_m)
        ax.set_ylim(y0 - margin_m, y1 + margin_m)
    else:
        ax.set_xlim(grid.x0, grid.x0 + grid.width * grid.cell)
        ax.set_ylim(grid.y0 - grid.height * grid.cell, grid.y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def _extent(grid: Grid) -> list[float]:
    return [grid.x0, grid.x0 + grid.width * grid.cell, grid.y0 - grid.height * grid.cell, grid.y0]


def fig1_study_area(
    grid: Grid, govs, forest: np.ndarray, fires: pd.DataFrame, out: Path, split: dict
) -> Path:
    """Governorates, forest cells, fire samples coloured by train / test / 2026 period."""
    fig, ax = plt.subplots(figsize=(8, 9))
    _land(ax, govs, grid)
    ax.imshow(
        np.where(forest, 1, np.nan),
        extent=_extent(grid),
        cmap=ListedColormap(["#9ccc9c"]),
        interpolation="nearest",
    )
    govs.to_crs(grid.crs).boundary.plot(ax=ax, color="#444444", linewidth=1.2)
    for _, g in govs.to_crs(grid.crs).iterrows():
        p = g.geometry.representative_point()
        ax.text(
            p.x,
            p.y,
            g["gov_name"],
            fontsize=12,
            ha="center",
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1},
        )
    groups = [
        ("train", split["train_years"], OKABE[0], "o"),
        ("test", split["test_years"], OKABE[5], "^"),
        ("external", split["external_years"], OKABE[3], "s"),
    ]
    for name, years, col, mk in groups:
        f = fires[fires["year"].isin(years)]
        if len(f):
            ax.scatter(
                f["x"],
                f["y"],
                s=14,
                c=col,
                marker=mk,
                edgecolors="white",
                linewidths=0.3,
                label=f"Fires {min(years)}" + (f"-{max(years)}" if max(years) > min(years) else "") + f" ({name}, n={len(f)})",
            )
    ax.plot([], [], "s", color="#9ccc9c", ms=10, label="Forest cell (tree + shrub >= 50 %)")
    ax.plot([], [], "s", color="#e6e6e6", ms=10, label="Other land (not modelled)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=12)
    _map_decor(ax, grid, govs)
    ax.set_title("Study area: five governorates of Northern Tunisia (EPSG:32632, 250 m grid)")
    return _save(fig, out)


def fig2_correlation(corr: pd.DataFrame, dropped: list[str], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), [f"{c} *" if c in dropped else c for c in corr.index])
    for i in range(len(corr)):
        for j in range(len(corr)):
            if abs(corr.values[i, j]) > 0.8 and i != j:
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r (training samples 2020-2023)")
    ax.set_title("Predictor correlation; * = dropped by |r| > 0.8 screening")
    return _save(fig, out)


def fig3_confusion(metrics: dict, out: Path, key: str = "tuned") -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, name in zip(axes, MODEL_LABEL, strict=True):
        c = metrics["models"][name][key]["test_t050"]["confusion"]
        m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(m[i, j]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color="white" if m[i, j] > m.max() / 2 else "black",
                )
        ax.set_xticks([0, 1], ["No fire", "Fire"])
        ax.set_yticks([0, 1], ["No fire", "Fire"])
        ax.set_xlabel("Predicted (threshold 0.5)")
        ax.set_ylabel("Observed")
        ax.set_title(MODEL_LABEL[name])
    fig.suptitle("Confusion matrices on the 2024-2025 test samples")
    return _save(fig, out)


def fig4_roc(preds: pd.DataFrame, metrics: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 7))
    y = preds["label"].to_numpy()
    for name in MODEL_LABEL:
        fpr, tpr, _ = roc_curve(y, preds[f"p_{name}"])
        m = metrics["models"][name]["tuned"]["test_t050"]
        lo, hi = m["ci95"]["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            color=MODEL_COLOR[name],
            lw=2.2,
            label=f"{MODEL_LABEL[name]}  AUC {m['roc_auc']:.3f} [{lo:.3f}-{hi:.3f}]",
        )
    ref = metrics["reference"]
    ax.plot([0, 1], [0, 1], ls=":", color="grey", label=f"Random  AUC {ref['random']['roc_auc']:.3f}")
    ax.plot([], [], " ", label=f"Month only  AUC {ref['month_only']['roc_auc']:.3f}")
    ax.plot([], [], " ", label=f"Weather only  AUC {ref['weather_only_rf']['roc_auc']:.3f}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    ax.set_title("ROC curves, test 2024-2025 (95 % bootstrap CI)")
    return _save(fig, out)


def fig5_importance(metrics: dict, out: Path, top: int = 12) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharex=False)
    for ax, name in zip(axes, MODEL_LABEL, strict=True):
        imp = pd.DataFrame(metrics["models"][name]["permutation_importance"]).head(top)[::-1]
        ax.barh(imp["feature"], imp["mean"], xerr=imp["std"], color=MODEL_COLOR[name])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(MODEL_LABEL[name])
        ax.set_xlabel("Decrease in ROC-AUC")
    fig.suptitle("Permutation importance on the test set (10 repeats)")
    return _save(fig, out)


def fig6_maps(grid: Grid, season: np.ndarray, names: list[str], govs, title: str, out: Path) -> Path:
    """Three susceptibility maps (same colour scale) + model disagreement (SD across models)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), layout="constrained")
    gb = govs.to_crs(grid.crs)
    stack = np.stack([season[names.index(f"susc_{n}")] for n in MODEL_LABEL])
    vmax = float(
        np.nanpercentile(stack, 99)
    )  # shared scale; 0-1 would push most cells into the darkest colours
    for ax, name in zip(axes.flat[:3], MODEL_LABEL, strict=True):
        _land(ax, govs, grid)
        im = ax.imshow(
            season[names.index(f"susc_{name}")],
            extent=_extent(grid),
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        gb.boundary.plot(ax=ax, color="#333333", linewidth=0.8)
        _map_decor(ax, grid, govs)
        ax.set_title(f"{MODEL_LABEL[name]}")
        fig.colorbar(im, ax=ax, shrink=0.7, extend="max", label="Relative susceptibility (not a probability)")
    ax = axes.flat[3]
    d = season[names.index("disagreement_sd")]
    _land(ax, govs, grid)
    im2 = ax.imshow(
        d,
        extent=_extent(grid),
        cmap="magma",
        vmin=0,
        vmax=float(np.nanpercentile(d, 99)),
        interpolation="nearest",
    )
    gb.boundary.plot(ax=ax, color="#333333", linewidth=0.8)
    _map_decor(ax, grid, govs)
    ax.set_title("Model disagreement")
    fig.colorbar(im2, ax=ax, shrink=0.7, extend="max", label="SD of susceptibility across the 3 models")
    fig.suptitle(title, fontsize=14)
    return _save(fig, out)


def class_map(
    grid: Grid, classes: np.ndarray, govs, burned: np.ndarray | None, title: str, out: Path
) -> Path:
    """Five risk classes (sequential single-hue) with MODIS burned cells outlined."""
    cmap = ListedColormap(["#fff5eb", "#fdbe85", "#fd8d3c", "#d94701", "#8c2d04"])
    fig, ax = plt.subplots(figsize=(8, 9))
    _land(ax, govs, grid)
    ax.imshow(
        np.where(classes > 0, classes, np.nan),
        extent=_extent(grid),
        cmap=cmap,
        norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5),
        interpolation="nearest",
    )
    if burned is not None:
        xc = grid.x0 + (np.arange(grid.width) + 0.5) * grid.cell  # cell centres, row 0 = north
        yc = grid.y0 - (np.arange(grid.height) + 0.5) * grid.cell
        ax.contour(
            xc, yc, (np.nan_to_num(burned) > 0.5).astype(float), levels=[0.5], colors=OKABE[4], linewidths=1.0
        )
        ax.plot([], [], color=OKABE[4], label="MODIS MCD64A1 burned (season)")
    for k, lab in enumerate(["Very low", "Low", "Moderate", "High", "Very high"]):
        ax.plot([], [], "s", ms=10, color=cmap(k), label=lab)
    govs.to_crs(grid.crs).boundary.plot(ax=ax, color="#333333", linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=12)
    _map_decor(ax, grid, govs)
    ax.set_title(title)
    return _save(fig, out)


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_pr(preds: pd.DataFrame, metrics: dict, out: Path) -> Path:
    """Precision-recall curves (threshold and imbalance extension), with the 0.5 and F1-optimal points."""
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(7, 7))
    y = preds["label"].to_numpy()
    for name in MODEL_LABEL:
        p = preds[f"p_{name}"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        m = metrics["models"][name]["tuned"]
        ax.plot(
            rec,
            prec,
            color=MODEL_COLOR[name],
            lw=2.2,
            label=f"{MODEL_LABEL[name]}  PR-AUC {m['test_t050']['pr_auc']:.3f}",
        )
        for key, marker in [("test_t050", "o"), ("test_tf1", "s")]:
            ax.plot(
                m[key]["recall"], m[key]["precision"], marker, ms=10, color=MODEL_COLOR[name], mec="black"
            )
    ax.axhline(y.mean(), ls=":", color="grey", label=f"No skill (fire share {y.mean():.2f})")
    ax.plot([], [], "o", color="white", mec="black", label="threshold 0.5")
    ax.plot([], [], "s", color="white", mec="black", label="F1-optimal threshold (chosen on 2020-2023)")
    ax.set_xlabel("Recall (share of fires detected)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=11)
    ax.set_title("Precision-recall curves, test 2024-2025")
    return _save(fig, out)


def fig_sensitivity(sens: dict, out: Path) -> Path:
    """Test ROC-AUC and F1 of the baseline models against the non-fire buffer and the sampling ratio."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey="row")
    for col, factor, xlab in [
        (0, "buffer_m", "Non-fire buffer around hotspots (m)"),
        (1, "ratio", "Fire : non-fire ratio"),
    ]:
        levels = list(sens[factor])
        for row, metric, ylab in [(0, "roc_auc", "Test ROC-AUC"), (1, "f1", "Test F1 (threshold 0.5)")]:
            ax = axes[row, col]
            for name in MODEL_LABEL:
                ax.plot(
                    range(len(levels)),
                    [sens[factor][lv][name][metric] for lv in levels],
                    "o-",
                    color=MODEL_COLOR[name],
                    lw=2,
                    label=MODEL_LABEL[name],
                )
            ax.set_xticks(range(len(levels)), levels)
            ax.set_ylabel(ylab)
            if row == 1:
                ax.set_xlabel(xlab)
            ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("Sensitivity to the non-fire sampling (baseline models, test 2024-2025)")
    return _save(fig, out)
