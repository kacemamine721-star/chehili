"""Vegetation labels from the regional agricultural maps (forest inventory SIFOP). Private data: never published.

Two formats: `for_*` + `par_*` (north) and one `sifop_*` file for all land (Kasserine, Kairouan).
The inventory is old (about 1993), so a stand only gives labels where it has not burned and still looks the same.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

CLASSES = ["aleppo_pine", "thuya", "other_conifer", "cork_oak", "zeen_oak", "mixed_broadleaf", "eucalyptus_acacia",
           "scrub_with_trees", "scrub", "steppe"]
FOREST = CLASSES[:7]
GROUP = {**dict.fromkeys(FOREST, "forest"), "scrub_with_trees": "open_scrub", "scrub": "open_scrub", "steppe": "steppe"}
# broad groups, added after the first result (D-039): the errors between neighbouring classes matter less for fire
BROAD = {**dict.fromkeys(CLASSES[:3], "conifer"), **dict.fromkeys(CLASSES[3:7], "broadleaf"),
         "scrub_with_trees": "scrub", "scrub": "scrub", "steppe": "steppe"}
# other oaks (7) are left out: too few and not one kind of fuel
FOR_COM = {1: "aleppo_pine", 2: "other_conifer", 3: "thuya", 4: "other_conifer", 5: "cork_oak", 6: "zeen_oak",
           8: "eucalyptus_acacia", 9: "eucalyptus_acacia", 10: "mixed_broadleaf", 11: "other_conifer",
           12: "mixed_broadleaf"}
SIFOP = {"H": "aleppo_pine", "M": "other_conifer", "T": "thuya", "R": "other_conifer", "L": "cork_oak",
         "Z": "zeen_oak", "E": "eucalyptus_acacia", "A": "eucalyptus_acacia", "F": "mixed_broadleaf"}


def classify_for(d: pd.DataFrame) -> pd.Series:
    """Class of `for_*` rows: forest types 1-3 by species, 4 = scrub with trees, 5 = scrub."""
    t = d["FOR_TYP"].astype(int)
    out = d["FOR_COM"].astype(int).map(FOR_COM).where(t.isin([1, 2, 3]))
    return out.mask(t == 4, "scrub_with_trees").mask(t == 5, "scrub")


def classify_sifop(d: pd.DataFrame) -> pd.Series:
    """Class of `sifop_*` rows: 11-13 forest by species, 14 and 15 scrub, 21-22 meadows and steppe."""
    c = d["CLASSE"].astype(str).str.strip()
    out = d["COMPO_U_PH"].astype(str).str.strip().map(SIFOP).where(c.isin(["11", "12", "13"]))
    return out.mask(c == "14", "scrub_with_trees").mask(c == "15", "scrub").mask(c.isin(["21", "22"]), "steppe")


def read_stands(root: Path, governorates: list[str], source_crs: str, crs: str) -> gpd.GeoDataFrame:
    """All labelled stands (veg, governorate, geometry) in `crs`. A governorate without a forest layer is an error."""
    out = []
    for g in governorates:
        files = {k: sorted((root / g).glob(f"{k}_*32.shp")) for k in ("for", "par", "sifop")}
        if not files["for"] and not files["sifop"]:
            raise FileNotFoundError(f"no forest layer in {root / g}")
        for kind, paths in files.items():
            for p in paths:
                d = gpd.read_file(p, encoding="latin1", on_invalid="fix").set_crs(source_crs)
                if kind == "par":
                    veg = pd.Series("steppe", index=d.index).where(d["PAR_TYP"].astype(int).isin([1, 2]))
                else:
                    veg = classify_for(d) if kind == "for" else classify_sifop(d)
                d = gpd.GeoDataFrame({"veg": veg, "governorate": g}, geometry=d.geometry, crs=d.crs)
                out.append(d[d["veg"].notna() & d.geometry.notna()].to_crs(crs))
    s = pd.concat(out, ignore_index=True)
    s["geometry"] = s.geometry.make_valid()
    return s


def candidates(stands: gpd.GeoDataFrame, burned, inside_m: float, spacing_m: float, seed: int) -> gpd.GeoDataFrame:
    """Random points well inside the stands and outside `burned`, at most one per square of `spacing_m` and class."""
    core = stands.assign(geometry=stands.geometry.buffer(-inside_m))
    core = core[~core.geometry.is_empty]
    n = np.ceil(core.area / spacing_m**2).astype(int)
    pts = core.geometry.sample_points(n, rng=seed).explode()
    p = gpd.GeoDataFrame(core.loc[pts.index, ["veg", "governorate"]].reset_index(drop=True),
                         geometry=pts.reset_index(drop=True), crs=stands.crs)
    p = p.sample(frac=1, random_state=seed)
    p = p[~p["veg"].isna() & ~p.geometry.isna()]
    hit = gpd.sjoin(p[["geometry"]], gpd.GeoDataFrame(geometry=list(burned), crs=stands.crs), predicate="intersects")
    p = p[~p.index.isin(hit.index)]
    sq = pd.DataFrame({"v": p["veg"], "i": p.geometry.x // spacing_m, "j": p.geometry.y // spacing_m})
    return p[~sq.duplicated()].reset_index(drop=True)
