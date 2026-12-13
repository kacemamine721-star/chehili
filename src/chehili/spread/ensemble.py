"""Ensemble of ForeFire runs over wind directions, scored as a burn probability (D-083).

Directions are angles in degrees, counterclockwise from the x axis (east) of the projected grid (EPSG:32632), as
`numpy.arctan2(y, x)`. Times are hours since the first pass. Areas in m^2 unless named `_ha`. Arrival points are the
D-073 cells (75 m) of `simulate.arrival_points`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def offsets_deg(n: int) -> np.ndarray:
    """`n` member offsets (degrees) from the mean wind direction, evenly around the circle, the first 0."""
    return np.arange(n) * 360.0 / n


def mean_direction(u, v) -> np.ndarray:
    """Unit vector where the speed-weighted mean wind blows to (the mean of the hourly vectors, D-080)."""
    m = np.array([np.mean(u), np.mean(v)], float)
    n = np.hypot(*m)
    if not n > 0:
        raise ValueError("no mean wind direction: the mean vector is zero")
    return m / n


def rotate(unit: np.ndarray, deg: float) -> np.ndarray:
    """`unit` turned counterclockwise by `deg` degrees."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * unit[0] - s * unit[1], s * unit[0] + c * unit[1]])


def signed_angle(frm: np.ndarray, to: np.ndarray) -> float:
    """Angle (degrees, in [-180, 180), counterclockwise positive) that turns direction `frm` onto `to`."""
    d = np.degrees(np.arctan2(to[1], to[0]) - np.arctan2(frm[1], frm[0]))
    return float((d + 180.0) % 360.0 - 180.0)


def prior_weights(deltas, offsets, half_width: float) -> np.ndarray:
    """D-083 prior: member m (offset o) weighs 1 + the number of `deltas` in (o - `half_width`, o + `half_width`]
    (angles wrapped), normalised to sum 1. With half_width = 180 / members the windows tile the circle."""
    deltas, offsets = np.asarray(deltas, float), np.asarray(offsets, float)
    d = (deltas[None, :] - offsets[:, None] + 180.0) % 360.0 - 180.0
    w = 1.0 + ((d > -half_width) & (d <= half_width)).sum(axis=1)
    return w / w.sum()


def uniform_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def burn_probability(arrival_h: np.ndarray, weights: np.ndarray, t: float) -> np.ndarray:
    """P(x, t): sum of the weights of the members (rows of `arrival_h`) that reached point x at or before `t`."""
    return (np.asarray(arrival_h) <= t).T.astype(float) @ np.asarray(weights, float)


def brier_sse(p: np.ndarray, observed: np.ndarray) -> float:
    """Brier score as a sum of squared errors over the points (D-083: the domain size does not change who wins)."""
    return float(np.sum((np.asarray(p, float) - np.asarray(observed, float)) ** 2))


def circle_rate(hours, areas_ha, start_ha: float, max_h: float) -> float:
    """Growth (m/h) of the equivalent radius of one fire: least-squares slope through the origin of
    sqrt(area seen / pi) - sqrt(start area / pi) against hours, on its passes after 0 h and up to `max_h`.
    NaN if it has no such pass."""
    h, a = np.asarray(hours, float), np.asarray(areas_ha, float) * 1e4
    keep = (h > 0) & (h <= max_h)
    if not keep.any():
        return float("nan")
    x, y = h[keep], np.sqrt(a[keep] / np.pi) - np.sqrt(start_ha * 1e4 / np.pi)
    return float((x * y).sum() / (x * x).sum())


def circle_burned(points: np.ndarray, center, start_m2: float, rate_m_h: float, t: float) -> np.ndarray:
    """Reference 2 of D-083: 1 inside the disc of radius sqrt(start / pi) + rate * t around `center`, else 0."""
    r = np.sqrt(start_m2 / np.pi) + rate_m_h * t
    return (np.hypot(points[:, 0] - center[0], points[:, 1] - center[1]) <= r).astype(float)


def jaccard(forecast: np.ndarray, observed: np.ndarray) -> float:
    """Jaccard index of two 0/1 arrays (NaN if both are empty)."""
    a, b = np.asarray(forecast) > 0.5, np.asarray(observed) > 0.5
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")


def to_blocks(d: dict, size_m: float, scar: np.ndarray | None = None) -> tuple[dict, np.ndarray | None]:
    """A fire's `.npz` dict (75 m points) grouped in square blocks of `size_m` (D-084, the observation's scale), on a
    grid from the south-west corner of the points' cells. A block: arrival of each run = the earliest of its points
    (NaN rows stay NaN); `first`/`last` = the earliest window of its known points seen (NaN if none); `known` = any
    point known; `inner` = every point inner; `start`, `outline` and `scar` = any point; `circle_dist` = the smallest
    distance of its points from the start centroid; `points` = the mean of its points. Other keys are kept."""
    pts = np.asarray(d["points"], float)
    cell = float(np.min(np.diff(np.unique(pts[:, 0])))) if len(np.unique(pts[:, 0])) > 1 else size_m
    x0, y0 = pts[:, 0].min() - cell / 2, pts[:, 1].min() - cell / 2
    key = np.column_stack([np.floor((pts[:, 0] - x0) / size_m), np.floor((pts[:, 1] - y0) / size_m)]).astype(np.int64)
    _, block = np.unique(key, axis=0, return_inverse=True)
    block = block.ravel()
    n = int(block.max()) + 1

    def agg(values, how, fill=np.nan):
        v = np.asarray(values, float)
        out = np.full(n, fill)
        getattr(np, how).at(out, block, v)
        return out

    known = np.asarray(d["known"], bool)
    seen = known & np.isfinite(np.asarray(d["first"], float))
    first = agg(np.where(seen, d["first"], np.inf), "minimum", np.inf)
    last = agg(np.where(seen, d["last"], np.inf), "minimum", np.inf)
    arr = np.asarray(d["arrival_h"], float)
    arr_b = np.full((arr.shape[0], n), np.inf)
    with np.errstate(invalid="ignore"):
        for r in range(arr.shape[0]):
            np.minimum.at(arr_b[r], block, arr[r])  # a NaN (failed run) propagates
    counts = np.bincount(block, minlength=n)
    mean_xy = np.column_stack([np.bincount(block, pts[:, i], n) / counts for i in (0, 1)])
    centre = np.asarray(d["start_centroid"], float)
    out = dict(d)
    out.update({
        "points": mean_xy,
        "arrival_h": arr_b,
        "first": np.where(np.isfinite(first), first, np.nan), "last": np.where(np.isfinite(last), last, np.nan),
        "known": agg(known, "maximum", 0) > 0,
        "inner": agg(np.asarray(d["inner"], bool), "minimum", 1) > 0,
        "start": agg(np.asarray(d["start"], bool), "maximum", 0) > 0,
        "outline": agg(np.asarray(d["outline"], bool), "maximum", 0) > 0,
        "circle_dist": agg(np.hypot(pts[:, 0] - centre[0], pts[:, 1] - centre[1]), "minimum", np.inf),
    })
    return out, (None if scar is None else agg(np.asarray(scar, bool), "maximum", 0) > 0)


def edge_flag(weights: np.ndarray, reached: np.ndarray, share: float) -> bool:
    """A fire is at the edge at a pass if members holding more than `share` of the weight reached the domain edge."""
    return bool(np.asarray(weights, float)[np.asarray(reached, bool)].sum() > share)


def fire_histogram(p: np.ndarray, observed: np.ndarray, width: float = 0.1) -> np.ndarray:
    """One fire's share of the reliability (D-083): per bin of `width` on P in (0, 1], the summed weight, weight * P and
    weight * observed of its cells with P > 0, each weighing 1/n so the fire weighs 1 (zeros if no cell has P > 0)."""
    n_bins = int(round(1 / width))
    acc = np.zeros((n_bins, 3))
    p, o = np.asarray(p, float), np.asarray(observed, float)
    pos = p > 0
    if pos.any():
        b = np.minimum(np.ceil(p[pos] / width - 1e-9).astype(int) - 1, n_bins - 1)
        w = np.full(pos.sum(), 1.0 / pos.sum())
        np.add.at(acc, b, np.column_stack([w, w * p[pos], w * o[pos]]))
    return acc


def reliability(histograms: list[np.ndarray], width: float = 0.1) -> dict:
    """Reliability over fires from their `fire_histogram`s (each fire weighs the same): `table` per bin (mean P,
    observed share, weight) and `ece`, the weighted mean of |observed share - mean P|. Cells with P = 0 are not in it
    (`zero_burned_share`); the start area, where every forecast is certain, is left out by the caller."""
    n_bins = int(round(1 / width))
    acc = np.sum(histograms, axis=0) if len(histograms) else np.zeros((n_bins, 3))
    used = acc[:, 0] > 0
    mean_p, share = np.full(n_bins, np.nan), np.full(n_bins, np.nan)
    mean_p[used], share[used] = acc[used, 1] / acc[used, 0], acc[used, 2] / acc[used, 0]
    table = pd.DataFrame({"from_p": np.arange(n_bins) * width, "to_p": (np.arange(n_bins) + 1) * width,
                          "weight": acc[:, 0], "mean_p": mean_p, "observed_share": share})
    ece = float((acc[used, 0] * np.abs(share[used] - mean_p[used])).sum() / acc[used, 0].sum()) if used.any() \
        else float("nan")
    return {"table": table, "ece": ece}


def zero_burned_share(p: np.ndarray, observed: np.ndarray) -> float:
    """Share of the cells given P = 0 that burned (NaN if none has P = 0)."""
    z = np.asarray(p, float) <= 0
    return float(np.asarray(observed, float)[z].mean()) if z.any() else float("nan")


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """Per column of `values` (members x points): the smallest value whose cumulative weight reaches `q`."""
    values = np.asarray(values, float)
    order = np.argsort(values, axis=0)
    cum = np.cumsum(np.asarray(weights, float)[order], axis=0)
    cols = np.arange(values.shape[1])
    idx = np.argmax(cum >= q - 1e-12, axis=0)
    return values[order[idx, cols], cols]


def arrival_coverage(arrival_h: np.ndarray, weights: np.ndarray, first: np.ndarray, last: np.ndarray,
                     known: np.ndarray, q: tuple[float, float]) -> dict:
    """On the points seen after the start: share whose observed window (first, last] meets the weighted
    [q0, q1] interval of member arrival times (never reached = infinite), and the points used."""
    new = known & np.isfinite(last) & (last > 0)
    if not new.any():
        return {"coverage": float("nan"), "points": 0}
    a = np.asarray(arrival_h, float)[:, new]
    lo, hi = weighted_quantile(a, weights, q[0]), weighted_quantile(a, weights, q[1])
    meets = (lo <= last[new]) & (hi > first[new])
    return {"coverage": float(meets.mean()), "points": int(new.sum())}


def band_passes(pass_h: np.ndarray, bands_h: list[list[float]]) -> dict[int, int]:
    """Band start (h) -> the first pass (index >= 1) whose hour lies in [from, to) (D-067: one pass per band)."""
    out = {}
    for lo, hi in bands_h:
        k = [i for i in range(1, len(pass_h)) if lo <= pass_h[i] < hi]
        if k:
            out[int(lo)] = k[0]
    return out


def score_fire(d: dict, edge: dict, weights: dict[str, np.ndarray], offsets: np.ndarray, circle_rate_m_h: float,
               scar: np.ndarray | None, bands_h: list[list[float]], edge_share: float,
               quantiles: tuple[float, float], width: float = 0.1) -> tuple[list[dict], dict, list[dict]]:
    """Brier scores of one fire (D-083) for each rate factor that ran with no failed member.

    `d`: the fire's `.npz` (arrival_h runs x points, rate_factor and wind per run, points, first, last, known, inner,
    start, outline, pass_h, start_centroid, start_m2: the start polygon's area); `edge`: (rate factor, wind,
    overpass) -> the run reached the domain edge;
    `weights`: name -> weights of the direction members in the order of `offsets`; `scar`: points in the burn scar
    (None: no unflagged scar). Forecasts: each ensemble weighting, `era5_run` (the single ERA5-Land run), `no_spread`,
    `circle`. Returns score rows (factor, forecast, overpass: a pass index, "effis_outline" or "scar", hours, at_edge,
    sse, points, band: "band_<from h>" for the first pass of each band, the end label, or None), reliability inputs
    {(factor, weighting, band or end label): (`fire_histogram`, zero burned share)} on the scored points outside the
    start area, and arrival coverage rows."""
    rows, rel, cover = [], {}, []
    pass_h, start, inner = d["pass_h"], d["start"].astype(bool), d["inner"].astype(bool)
    last = np.where(np.isfinite(d["first"]), d["last"], np.inf)
    by_pass = {k: f"band_{h}" for h, k in band_passes(pass_h, bands_h).items()}
    winds = d["wind"].astype(str)
    for k_rate in sorted(set(d["rate_factor"].tolist())):
        sel = np.isclose(d["rate_factor"], k_rate)
        era = np.flatnonzero(sel & (winds == "era5"))
        dirs = [np.flatnonzero(sel & (winds == str(float(o)))) for o in offsets]
        if len(era) != 1 or any(len(x) != 1 for x in dirs):
            raise ValueError(f"factor {k_rate}: the runs are not one era5 and one per direction")
        idx = np.array([x[0] for x in dirs])
        arr = d["arrival_h"][idx].astype(float)
        if np.isnan(arr).any() or np.isnan(d["arrival_h"][era[0]]).any():
            continue  # a failed member: the ensemble of this factor is incomplete (reported by the caller)
        era_h = d["arrival_h"][era[0]].astype(float)
        labels = [(k, pass_h[k], last <= pass_h[k], inner & d["known"].astype(bool)) for k in range(1, len(pass_h))]
        labels.append(("effis_outline", pass_h[-1], d["outline"].astype(bool), inner))
        if scar is not None:
            labels.append(("scar", pass_h[-1], scar, inner))
        for k, t, obs, mask in labels:
            k_edge = len(pass_h) - 1 if isinstance(k, str) else k
            reached = np.array([edge[(k_rate, str(float(o)), k_edge)] for o in offsets])
            label = k if isinstance(k, str) else by_pass.get(k)
            common = {"factor": k_rate, "overpass": str(k), "band": label, "hours": float(t), "points": int(mask.sum())}
            o = obs[mask].astype(float)
            forecasts = {name: (burn_probability(arr, w, t), edge_flag(w, reached, edge_share))
                         for name, w in weights.items()}
            forecasts["era5_run"] = ((era_h <= t).astype(float), bool(edge[(k_rate, "era5", k_edge)]))
            forecasts["no_spread"] = (start.astype(float), False)
            if "circle_dist" in d:  # blocks (D-084): burned if any of its points is in the disc
                r = np.sqrt(float(d["start_m2"]) / np.pi) + circle_rate_m_h * t
                forecasts["circle"] = ((d["circle_dist"] <= r).astype(float), False)
            else:
                forecasts["circle"] = (circle_burned(d["points"], d["start_centroid"], float(d["start_m2"]),
                                                     circle_rate_m_h, t), False)
            for name, (p, at_edge) in forecasts.items():
                jac = jaccard(p[mask], o) if name not in weights else float("nan")
                rows.append({**common, "forecast": name, "at_edge": at_edge, "sse": brier_sse(p[mask], o),
                             "jaccard": jac})
                if name in weights and label is not None:
                    m = mask & ~start
                    rel[(k_rate, name, label)] = (fire_histogram(p[m], obs[m], width), zero_burned_share(p[m], obs[m]))
        for name, w in weights.items():
            cover.append({"factor": k_rate, "forecast": name,
                          **arrival_coverage(arr, w, d["first"], d["last"], d["known"].astype(bool) & inner,
                                             quantiles)})
    return rows, rel, cover



REFERENCES = ("no_spread", "circle", "era5_run")


def jaccard_answer(scores: pd.DataFrame, pass_labels: list[str], max_edge: float, forecast: str = "era5_run",
                   reference: str = "no_spread") -> dict:
    """D-072 question 2 on these masks (D-084): in every comparable band, `forecast` has a higher Jaccard than
    `reference` in more than half of the fires (ties are not wins). Per band: fires, edge share, share better."""
    out, got = {}, []
    for label in pass_labels:
        s = scores[scores["band"] == label]
        c = s[s["forecast"] == forecast].set_index("effis_id")
        r = s[s["forecast"] == reference].set_index("effis_id")
        j = c[["jaccard", "at_edge"]].join(r[["jaccard", "at_edge"]], lsuffix="_c", rsuffix="_r", how="inner")
        if not len(j):
            continue
        edge = float(max(j["at_edge_c"].mean(), j["at_edge_r"].mean()))
        better = float((j["jaccard_c"].fillna(0) > j["jaccard_r"].fillna(0)).mean())
        out[label] = {"fires": len(j), "edge_share": edge, "comparable": edge <= max_edge, "better_share": better}
        if edge <= max_edge:
            got.append(better > 0.5)
    return {"beats": bool(all(got)) if got else None, "by_band": out}


def compare(scores: pd.DataFrame, forecast: str, reference: str, label: str, max_edge: float) -> dict | None:
    """`forecast` against `reference` at one band or end label, on the fires both have (one row per fire): the
    share of fires where its Brier sum is lower (ties are not wins), the medians, and whether the label is
    comparable (at most `max_edge` of the fires of either at the domain edge, D-067)."""
    s = scores[scores["band"] == label]
    c = s[s["forecast"] == forecast].set_index("effis_id")
    r = s[s["forecast"] == reference].set_index("effis_id")
    j = c[["sse", "at_edge"]].join(r[["sse", "at_edge"]], lsuffix="_c", rsuffix="_r", how="inner")
    if not len(j):
        return None
    edge = float(max(j["at_edge_c"].mean(), j["at_edge_r"].mean()))
    return {"fires": len(j), "edge_share": edge, "comparable": edge <= max_edge,
            "better_share": float((j["sse_c"] < j["sse_r"]).mean()),
            "sse_median": [float(j["sse_c"].median()), float(j["sse_r"].median())]}


def answers(scores: pd.DataFrame, hists: dict[str, list[np.ndarray]], forecast: str, pass_labels: list[str],
            end_labels: list[str], max_edge: float, ece_limits: list[float], width: float = 0.1) -> dict:
    """The fixed questions of D-083 for one weighting (`forecast`) on one set of fires and one rate factor.
    `hists`: label -> the `fire_histogram`s of the fires. Questions 1-3: in every comparable band, a lower Brier sum
    than the reference in more than half of the fires (None: no comparable band); question 4: the ECE at most each
    limit in every comparable band; at the end labels, the same per label (None where not comparable)."""
    by_label = {}
    for label in pass_labels + end_labels:
        cmp = {ref: compare(scores, forecast, ref, label, max_edge) for ref in REFERENCES}
        if cmp["no_spread"] is None:
            continue
        rel = reliability(hists.get(label, []), width)
        by_label[label] = {"against": cmp, "ece": rel["ece"], "reliability": rel["table"]}

    def verdict(labels: list[str], ok) -> bool | None:
        got = [ok(by_label[x]) for x in labels if x in by_label and by_label[x]["against"]["no_spread"]["comparable"]]
        return bool(all(got)) if got else None

    def wins(ref: str):
        return lambda b: b["against"][ref] is not None and b["against"][ref]["better_share"] > 0.5

    compared = [x for x in pass_labels if x in by_label and by_label[x]["against"]["no_spread"]["comparable"]]
    out = {"beats_no_spread": verdict(pass_labels, wins("no_spread")),
           "beats_circle": verdict(pass_labels, wins("circle")),
           "beats_era5_run": verdict(pass_labels, wins("era5_run")),
           "reliable": {str(x): verdict(pass_labels, lambda b, x=x: b["ece"] <= x) for x in ece_limits},
           "bands_compared": compared,
           "end": {x: {"beats_no_spread": verdict([x], wins("no_spread")), "beats_circle": verdict([x], wins("circle")),
                       "beats_era5_run": verdict([x], wins("era5_run")),
                       "reliable": {str(e): verdict([x], lambda b, e=e: b["ece"] <= e) for e in ece_limits}}
                   for x in end_labels if x in by_label}}
    return {"answers": out, "by_label": by_label}
