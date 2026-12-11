"""Figures. Text >= 12 pt, colour-blind-safe palettes, maps with scale bar and
north arrow. Every figure is drawn from files the pipeline wrote; nothing is typed in by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chehili.geo.grid import Grid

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


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


MC_PANELS = [
    ("case_control", "roc_auc", "Case-control test\nROC-AUC"),
    ("population", "roc_auc", "Population test\nROC-AUC (weighted)"),
    ("population", "within_month_auc", "Population test\nwithin-month AUC"),
    ("population", "capture_top10", "Population test\nfires in top 10 %"),
]


def fig_spread_gsa(sobol: pd.DataFrame, out: Path) -> Path:
    """Sobol total-order (bars) and first-order (dots) indices per factor and fuel model, one panel per output."""
    outputs = list(dict.fromkeys(sobol["output"]))
    fuels = list(dict.fromkeys(sobol["fuel_model"]))
    factors = list(dict.fromkeys(sobol["factor"]))
    fig, axes = plt.subplots(1, len(outputs), figsize=(7.5 * len(outputs), 0.55 * len(factors) * 1.6 + 2),
                             sharey=True, squeeze=False)
    h = 0.8 / len(fuels)
    colors = (OKABE * 2)[: len(fuels)]
    for ax, o in zip(axes[0], outputs, strict=True):
        sub = sobol[sobol["output"] == o]
        for k, fm in enumerate(fuels):
            s = sub[sub["fuel_model"] == fm].set_index("factor").reindex(factors)
            y = np.arange(len(factors)) + (k - (len(fuels) - 1) / 2) * h
            ax.barh(y, s["ST"], height=h, color=colors[k], alpha=0.85, label=fm,
                    xerr=s["ST_conf"], error_kw={"lw": 0.8})
            ax.plot(s["S1"], y, "k.", ms=4)
        ax.set_title(o.replace("_", " "))
        ax.set_xlabel("Sobol index (bar: total ST, dot: first-order S1)")
        ax.set_xlim(0, None)
        ax.grid(axis="x", alpha=0.3)
    axes[0, 0].set_yticks(range(len(factors)), [f.replace("_", " ") for f in factors])
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(title="fuel model", fontsize=10, loc="lower right")
    fig.suptitle("Rothermel surface fire: global sensitivity under Tunisian fire-day weather")
    return _save(fig, out)


def fig_effis_check(ba, govs, grid: Grid, by_size: pd.DataFrame, out: Path,
                    vertical: bool = False) -> Path:
    """EFFIS polygons coloured by S-NPP match + match and burned-product agreement by size class."""
    if vertical:
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 13.5),
                                     gridspec_kw={"height_ratios": [1.45, 1.0]})
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 7),
                                     gridspec_kw={"width_ratios": [1.25, 1]})
    _land(ax, govs, grid)
    govs.to_crs(grid.crs).boundary.plot(ax=ax, color="#888888", lw=0.5, zorder=1)
    groups = [(ba["matched"] == True, OKABE[2], "with S-NPP detection"),  # noqa: E712 (NaN-aware)
              (ba["matched"] == False, OKABE[5], "no S-NPP detection"),  # noqa: E712
              (ba["matched"].isna(), "#777777", "before S-NPP, not checked")]
    for mask, col, lab in groups:
        sub = ba[mask.to_numpy()]
        if len(sub):
            sub.plot(ax=ax, color=col, edgecolor=col, lw=0.6, zorder=2)
            # small polygons are invisible at this scale: mark them with a dot
            ax.plot(sub.centroid.x, sub.centroid.y, "o", ms=2.5, color=col, zorder=3,
                    label=f"EFFIS polygon {lab} (n={len(sub)})")
    _map_decor(ax, grid, govs)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_title(f"EFFIS burnt areas {int(ba['year'].min())}-{int(ba['year'].max())} in the study grid")
    x = np.arange(len(by_size))
    w = 0.27
    for k, (col, lab, c) in enumerate([("match_rate", "S-NPP detection", OKABE[2]),
                                       ("modis_any_rate", "MCD64A1 burned cell", OKABE[0]),
                                       ("viirs_any_rate", "VNP64A1 burned cell", OKABE[1])]):
        bx.bar(x + (k - 1) * w, by_size[col], w, color=c, label=lab)
    bx.set_xticks(x, [f"{s} ha\n(n={int(n)})" for s, n in zip(by_size["size_class"], by_size["n"], strict=True)])
    bx.set_ylim(0, 1)
    bx.set_ylabel("Share of EFFIS polygons confirmed")
    bx.grid(axis="y", alpha=0.3)
    bx.legend(loc="upper left", fontsize=9)
    bx.set_title("Independent confirmation by size class")
    fig.tight_layout()
    return _save(fig, out)


def fig_forward(rows: pd.DataFrame, summ: pd.DataFrame, out: Path) -> Path:
    """Forward chaining: within-month AUC per test year (left) and its mean with 95 % interval (right)."""
    label = {**MODEL_LABEL, "past_fire_density": "Past-fire density", "weather_only_rf": "Weather only (RF)",
             "month_only": "Month only"}
    color = {**MODEL_COLOR, "past_fire_density": "#444444", "weather_only_rf": "#8a8a8a", "month_only": "#bdbdbd"}
    r = rows[(rows["variant"] == "full") & (rows["metric"] == "within_month_auc")]
    s = summ[(summ["variant"] == "full") & (summ["metric"] == "within_month_auc")].set_index("scorer")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.1, 1]})
    for k in [k for k in label if k != "month_only"]:
        g = r[r["scorer"] == k].sort_values("test_year")
        a.plot(g["test_year"], g["value"], color=color[k], marker="o", ms=6, lw=2,
               ls="-" if k in MODEL_LABEL else "--", label=label[k])
    n = r.groupby("test_year")["n_fire"].first()
    a.set_xticks(n.index, [f"{y}\n{v} fires" for y, v in n.items()], fontsize=10)
    a.axhline(0.5, color="black", lw=0.8)
    a.set_ylabel("Within-month ROC-AUC")
    a.set_title("Each year predicted from earlier years only")
    a.legend(frameon=False, ncol=2, loc="lower left", fontsize=11)
    order = list(s.sort_values("mean").index)
    for i, k in enumerate(order):
        b.plot([s.loc[k, "lo"], s.loc[k, "hi"]], [i, i], color=color[k], lw=3)
        b.plot(s.loc[k, "mean"], i, "o", color=color[k], ms=9)
    b.set_yticks(range(len(order)), [label[k] for k in order])
    b.axvline(0.5, color="black", lw=0.8)
    b.set_xlabel("Fire-weighted mean, 95 % interval over years")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, out)


def plot_fire(shapes, table: pd.DataFrame, out: Path, fuel: str = "one fuel (SH5)") -> Path:
    """One panel per satellite pass: area seen (filled), ForeFire's area (outline), EFFIS outline (black) and the
    start shape (grey). `shapes` and `table` come from `chehili forefire`; `fuel` names the run shown."""
    from matplotlib_scalebar.scalebar import ScaleBar

    passes = table[table["overpass"] != "effis_outline"].reset_index(drop=True)
    n = len(passes)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.6 * rows), squeeze=False)
    outline = shapes[shapes["kind"] == "effis_outline"]
    start = shapes[shapes["kind"] == "start"]
    x0, y0, x1, y1 = shapes.total_bounds
    pad = 0.05 * max(x1 - x0, y1 - y0)
    for ax, (_, r) in zip(axes.flat, passes.iterrows(), strict=False):
        k = int(r["overpass"])
        obs = shapes[(shapes["kind"] == "observed") & (shapes["overpass"] == k)]
        simu = shapes[(shapes["kind"] == "simulated") & (shapes["overpass"] == k)]
        obs.plot(ax=ax, color=OKABE[0], alpha=0.45, linewidth=0)
        start.plot(ax=ax, color="0.6", alpha=0.8, linewidth=0)
        outline.boundary.plot(ax=ax, color="black", linewidth=1)
        simu.boundary.plot(ax=ax, color=OKABE[5], linewidth=1.8)
        ax.set_title(f"pass {k}, +{r['hours']:.1f} h ({r['satellite']})\nJaccard {r['jaccard']:.2f}, "
                     f"area ratio {r['area_ratio']:.2f}", fontsize=12)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        if r.get("reached_edge"):
            ax.text(0.02, 0.02, "reached the domain edge", transform=ax.transAxes, fontsize=12, color=OKABE[5])
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].add_artist(ScaleBar(1.0, units="m", location="lower left", box_alpha=0.8,
                                     font_properties={"size": 12}))
    handles = [mpl.patches.Patch(color=OKABE[0], alpha=0.45, label="Seen by VIIRS up to this pass"),
               mpl.lines.Line2D([], [], color=OKABE[5], linewidth=1.8, label=f"ForeFire, {fuel}"),
               mpl.lines.Line2D([], [], color="black", linewidth=1, label="EFFIS final outline"),
               mpl.patches.Patch(color="0.6", label="Start: first pass")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"ForeFire, fire {shapes['effis_id'].iloc[0]}: {fuel} (north up)", fontsize=13)
    return _save(fig, out)
