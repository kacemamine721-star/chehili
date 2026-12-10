"""Vegetation labels: codes, points well inside unburned stands, map squares (synthetic only)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from chehili.fuel import check as ck
from chehili.fuel import compare as cp
from chehili.fuel import embeddings as em
from chehili.fuel import labels as lb
from chehili.fuel import model as fm
from chehili.fuel import page


def test_codes_become_classes():
    d = pd.DataFrame({"FOR_TYP": [1, 4, 5, 6, 1], "FOR_COM": [5, 5, 0, 0, 7]})
    assert lb.classify_for(d).fillna("-").tolist() == ["cork_oak", "scrub_with_trees", "scrub", "-", "-"]
    s = pd.DataFrame({"CLASSE": ["11", "14", "15", "22", "40"], "COMPO_U_PH": ["H", "H", None, "31", None]})
    assert lb.classify_sifop(s).fillna("-").tolist() == ["aleppo_pine", "scrub_with_trees", "scrub", "steppe", "-"]


def test_points_are_inside_unburned_and_spread():
    stands = gpd.GeoDataFrame({"veg": ["scrub", "cork_oak"], "governorate": "a"},
                              geometry=[box(0, 0, 2000, 2000), box(2000, 0, 2080, 2000)], crs=32632)
    burned = box(0, 0, 1000, 2000)
    p = lb.candidates(stands, [burned], 50, 200, 1)
    assert set(p["veg"]) == {"scrub"}  # the second stand is too narrow
    assert p.geometry.x.between(1000, 1950).all() and p.geometry.y.between(50, 1950).all()
    assert not pd.DataFrame({"i": p.geometry.x // 200, "j": p.geometry.y // 200}).duplicated().any()


def test_blocks_group_by_square():
    b = fm.blocks(np.array([0.0, 9999, 10001, 5]), np.array([0.0, 5, 5, 10001]), 10000)
    assert b[0] == b[1] and len(set(b)) == 3


def test_linear_weights_give_the_same_answer_as_the_model():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 64)) * 0.1 + 0.05
    y = np.array(["a", "b", "c"])[np.argmax(x[:, :3], axis=1)]
    clf = fm.models(0)["embedding_linear"][1].fit(x, y)
    w, b = fm.linear_weights(clf)
    assert np.allclose(x @ w.T + b, clf.decision_function(x))
    best, sure = fm.classify(x, w, b)
    assert (clf.classes_[best] == clf.predict(x)).all() and np.allclose(sure, 100 * clf.predict_proba(x).max(axis=1))


def test_common_classes_count_more():
    veg = pd.Series(["a"] * 75 + ["b"] * 25)
    assert np.allclose(np.exp(fm.area_shift(["a", "b"], veg, 1)), [0.75, 0.25])
    assert (fm.area_shift(["a", "b"], veg, 0) == 0).all()


def test_crop_codes():
    got = lb.classify_tag(pd.Series(["110", "200.0", "404", "403", "410", "500", "700", None]))
    assert got.fillna("-").tolist() == ["field", "orchard", "orchard", "field", "orchard", "orchard", "-", "-"]


def test_even_needs_the_same_class_all_around():
    layer = gpd.GeoDataFrame({"veg": ["field", "orchard"]}, crs=32632,
                             geometry=[box(0, 0, 500, 500), box(500, 0, 1000, 500)])
    pts = gpd.GeoSeries(gpd.points_from_xy([250, 480, 750, 990], [250] * 4), index=[3, 5, 8, 9], crs=32632)
    assert lb.even(pts, layer, 50).fillna("-").to_dict() == {3: "field", 5: "-", 8: "orchard", 9: "-"}


def test_inventory_comes_before_crops():
    stands = gpd.GeoDataFrame({"veg": ["scrub"]}, geometry=[box(0, 0, 10, 10)], crs=32632)
    crops = gpd.GeoDataFrame({"veg": ["field"]}, geometry=[box(0, 0, 20, 10)], crs=32632)
    pts = gpd.GeoSeries(gpd.points_from_xy([5, 15, 25], [5, 5, 5]), crs=32632)
    assert lb.label_at(pts, stands, crops).fillna("-").tolist() == ["scrub", "field", "-"]


def test_embedding_values_and_blocks():
    v = em.decode(np.array([-128, -127, 0, 64], "int8"))
    assert np.isnan(v[0]) and np.allclose(v[1:], [-((127 / 127.5) ** 2), 0, (64 / 127.5) ** 2])
    assert em.block_of(500000, 4096000) == ((500000 - em.ORIGIN) // em.SIDE, 200)
    assert em.block_of(499999, 4095999) == ((500000 - em.ORIGIN) // em.SIDE - 1, 199)


def test_map_score_corrects_the_areas():
    veg = np.repeat([1, 9, 12], [100, 300, 600]).reshape(10, 100)
    d = ck.draw(veg, 5, 1)
    assert len(d) == 15 and set(d["veg"][:3]) == {1, 9, 12} and (veg[d["row"], d["col"]] == d["veg"]).all()
    stratum = pd.Series(np.repeat([1, 9, 12], 10))
    truth = pd.Series(["wooded"] * 10 + ["scrub"] * 5 + ["wooded"] * 5 + ["field"] * 10)
    total, g = ck.score(stratum, truth, pd.Series({1: 100.0, 9: 300.0, 12: 600.0}))
    g = g.set_index("group")
    assert np.isclose(total["accuracy"], 0.85) and np.isclose(g.loc["wooded", "area_ha"], 250)
    assert np.isclose(g.loc["scrub", "users_accuracy"], 0.5) and np.isclose(g.loc["wooded", "producers_accuracy"], 0.4)


def test_map_score_with_strata_of_another_map():
    """Stehman (2014): a map scored on points drawn by the classes of another map."""
    stratum = pd.Series([1] * 4 + [9] * 4)
    truth = pd.Series(["wooded", "wooded", "wooded", "scrub", "scrub", "scrub", "scrub", "wooded"])
    mapped = pd.Series(["wooded", "wooded", "scrub", "scrub", "scrub", "scrub", "wooded", "wooded"])
    total, g = ck.score_map(stratum, mapped, truth, pd.Series({1: 50.0, 9: 50.0}))
    g = g.set_index("group")
    assert np.isclose(total["accuracy"], 0.75) and np.isclose(g.loc["wooded", "mapped_ha"], 50)
    assert np.isclose(g.loc["wooded", "users_accuracy"], 0.75)
    assert np.isclose(g.loc["wooded", "producers_accuracy"], 0.75)
    same, _ = ck.score(stratum, truth, pd.Series({1: 50.0, 9: 50.0}))
    assert np.isclose(same["accuracy"], ck.score_map(stratum, stratum.map(ck.GROUP), truth,
                                                     pd.Series({1: 50.0, 9: 50.0}))[0]["accuracy"])


def test_glc_codes_in_our_groups():
    codes = [52, 72, 92, 121, 152, 12, 20, 190, 0]
    assert list(cp.groups(codes, cp.CHECK)) == ["wooded", "wooded", "wooded", "scrub", "open_land", "orchard", "field",
                                                "other", "other"]
    assert list(cp.groups(codes, cp.BROAD)) == ["broadleaf", "conifer", "mixed", "scrub", "steppe", "farm", "farm",
                                                "other", "other"]
    with pytest.raises(ValueError):
        cp.groups([300], cp.CHECK)


def test_a_group_only_the_map_has_is_a_miss_not_a_class():
    truth = pd.Series(["conifer", "conifer", "broadleaf", "broadleaf"])
    r = cp.agreement(truth, pd.Series(["conifer", "mixed", "broadleaf", "broadleaf"]))
    assert np.isclose(r["agreement"], 0.75) and np.isclose(r["macro_f1"], (2 / 3 + 1) / 2)
    g = cp.per_group(truth, pd.Series(["conifer", "mixed", "broadleaf", "broadleaf"])).set_index("group")
    assert list(g.index) == ["broadleaf", "conifer"] and np.isclose(g.loc["conifer", "recall"], 0.5)


def test_model_of_all_years_follows_a_drift_the_2024_model_misses():
    rng = np.random.default_rng(0)
    rows = []
    for kind, n in (("train", 400), ("test", 400)):
        x, y = rng.uniform(0, 40000, n), rng.uniform(0, 40000, n)
        veg = np.where(np.arange(n) % 2, "scrub", "field")
        for year, drift in ((2018, 1.0), (2024, 0.0)):
            e = rng.normal(0, 0.05, (n, 64))
            e[:, 0] += np.where(veg == "scrub", 1.0, -1.0)
            e[:, 1] += np.where(veg == "scrub", drift * 2.0, 0.0)  # scrub of 2018 also moves along band 1
            e[:, 0] -= np.where(veg == "scrub", drift * 2.0, 0.0)  # ... and looks like field on band 0
            rows.append(pd.DataFrame(e, columns=fm.EMBEDDING).assign(kind=kind, point=np.arange(n), year=year, x=x, y=y,
                                                                      veg=veg))
    d = pd.concat(rows, ignore_index=True)
    train, test = d[d["kind"] == "train"], d[d["kind"] == "test"]
    pred = fm.cross_validate_years(train, test, 4, 10000, 0.0, 42, 2024)
    truth = test[test["year"] == 2024].sort_values("point")["veg"].to_numpy()
    acc = {k: (v == truth).mean() for k, v in pred.items()}
    assert acc[("model_base", 2024)] > 0.95 and acc[("model_years", 2024)] > 0.95
    assert acc[("model_base", 2018)] < 0.7 and acc[("model_years", 2018)] > 0.95


def test_guard_sends_changed_or_burned_land_to_the_year_before():
    before = np.array([[72, 72, 120, 10]])
    after = np.array([[52, 130, 121, 10]])
    burned = np.array([[False, False, False, True]])
    assert cp.guard(before, after, burned).tolist() == [[False, True, False, True]]


def test_verdict_needs_most_fires_to_pass_both_checks():
    rows = pd.DataFrame({"variant": ["a"] * 4 + ["b"] * 4, "effis_id": list("wxyz") * 2,
                         "stable_same_group": [0.9, 0.9, 0.9, 0.5, 0.9, 0.9, 0.5, 0.5],
                         "inside_changed_group": [0.5] * 8, "outside_changed_group": [0.1] * 8,
                         "inside_px": [10.0] * 8})
    v = cp.verdict(rows, 0.85, 2.0, 0.75).set_index("variant")
    assert v.loc["a", "passes"] and not v.loc["b", "passes"] and v.loc["b", "passes_b"]
    assert np.isclose(v.loc["a", "pass_both"], 0.75)


def test_fuel_classes_cover_every_class_and_the_check_groups():
    assert set(lb.FUEL) == set(lb.CLASSES) and set(lb.FUEL_CLASSES) == set(ck.FUEL_GROUP)
    assert lb.FUEL["scrub_with_trees"] == "scrub" and ck.FUEL_GROUP["scrub"] == "scrub"


def test_ties_go_to_the_simpler_model():
    s = pd.Series({"linear": 0.600, "linear_canopy": 0.605, "boosting": 0.640, "mlp": 0.645})
    assert fm.choose(s) == "boosting" and fm.choose(pd.Series({"linear": 0.6, "boosting": 0.605})) == "linear"


def test_every_variant_learns_a_clear_difference():
    rng = np.random.default_rng(1)
    n = 600
    veg = np.where(np.arange(n) % 2, "scrub", "field")
    d = pd.DataFrame(rng.normal(0, 0.05, (n, 64)), columns=fm.EMBEDDING).assign(
        x=rng.uniform(0, 40000, n), y=rng.uniform(0, 40000, n), fuel=veg, eth=np.where(veg == "scrub", 2.0, 0.0),
        meta_mean=0.0, meta_tc2=0.0)
    d["A00"] += np.where(veg == "scrub", 0.5, -0.5)
    pred = fm.cross_validate_variants(d, d, fm.variants(42), "fuel", 3, 10000, 0.0, 42)
    assert list(pred) == fm.SIMPLE_FIRST and all((v == d["fuel"]).mean() > 0.95 for v in pred.values())


def test_new_points_keep_away_from_the_blind_points():
    veg = np.repeat([1, 9], [5000, 5000]).reshape(100, 100)
    d = ck.draw(veg, {1: 20, 9: 30}, 3, np.array([[10, 10], [80, 50]]), 15)
    assert d["veg"].value_counts().to_dict() == {1: 20, 9: 30}
    assert (np.hypot(d["row"] - 10, d["col"] - 10) > 15).all() and (np.hypot(d["row"] - 80, d["col"] - 50) > 15).all()
    assert (veg[d["row"], d["col"]] == d["veg"]).all()


def test_two_people_agree():
    a = pd.Series(["wooded", "wooded", "field", "field", "scrub"], index=[1, 2, 3, 4, 9])
    b = pd.Series(["wooded", "field", "field", "field"], index=[1, 2, 3, 4])
    r = ck.agreement(a, b)
    assert r["points"] == 4 and np.isclose(r["agreement"], 0.75) and np.isclose(r["kappa"], 0.5)


def test_new_order_keeps_the_turns():
    p = page.reorder([[i, []] for i in range(24)], 12, 2)
    ids = [q[0] for q in p]
    assert sorted(ids) == list(range(24)) and ids != sorted(ids) and {i // 12 for i in ids[:12]} in ({0}, {1})


def test_embedding_window_joins_blocks_north_up(tmp_path):
    """A window across four blocks returns each block's pixels where they are on the ground (synthetic blocks)."""
    import rasterio
    from rasterio.transform import from_origin

    from chehili.fuel import embeddings as em

    for i in (10, 11):
        for j in (200, 201):
            a = np.zeros((64, em.BLOCK, em.BLOCK), "int8")
            a[0] = i - 10 + 2 * (j - 200)  # block code in band 0
            a[1] = np.arange(em.BLOCK, dtype=int)[:, None] % 100  # row number in band 1 (row 0 = north)
            with rasterio.open(em.path_of(tmp_path, i, j), "w", driver="GTiff", width=em.BLOCK, height=em.BLOCK,
                               count=64, dtype="int8", crs="EPSG:32632", nodata=em.NODATA,
                               transform=from_origin(em.ORIGIN + i * em.SIDE, (j + 1) * em.SIDE, em.CELL,
                                                     em.CELL)) as d:
                d.write(a)
    west, north = em.ORIGIN + 11 * em.SIDE - 5 * em.CELL, 201 * em.SIDE + 3 * em.CELL  # 5 px W, 3 px N of a corner
    w = em.window(tmp_path, west, north, 10, 8)
    assert w.shape == (64, 8, 10)
    np.testing.assert_array_equal(w[0, :3, :5], 2)  # north-west: block (10, 201)
    np.testing.assert_array_equal(w[0, :3, 5:], 3)  # north-east: block (11, 201)
    np.testing.assert_array_equal(w[0, 3:, :5], 0)  # south-west: block (10, 200)
    np.testing.assert_array_equal(w[0, 3:, 5:], 1)  # south-east: block (11, 200)
    assert w[1, 2, 0] == (em.BLOCK - 1) % 100 and w[1, 3, 0] == 0  # last row of the north block, first of the south one
    assert (em.window(tmp_path, west + 20 * em.SIDE, north, 4, 4) == em.NODATA).all()  # no block: missing, not zero
