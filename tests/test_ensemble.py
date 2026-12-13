"""Wind ensemble scored as a burn probability (D-083): hand-computed values on tiny synthetic cases (no real data)."""
import numpy as np
import pandas as pd
import pytest

from chehili.spread import ensemble as ens


def test_offsets_rotation_and_signed_angle():
    np.testing.assert_allclose(ens.offsets_deg(12), np.arange(0, 360, 30))
    np.testing.assert_allclose(ens.rotate(np.array([1.0, 0.0]), 90), [0.0, 1.0], atol=1e-12)
    assert ens.signed_angle(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90)
    assert ens.signed_angle(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(-90)
    assert ens.signed_angle(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-180)
    np.testing.assert_allclose(ens.mean_direction([3.0, 1.0], [0.0, 0.0]), [1.0, 0.0])
    with pytest.raises(ValueError):
        ens.mean_direction([1.0, -1.0], [0.0, 0.0])


def test_prior_weights_count_the_other_fires_in_each_window_plus_one():
    w = ens.prior_weights([0, 10, 20, -170, 100], ens.offsets_deg(12), 15)
    expected = np.array([3, 2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1]) / 17
    np.testing.assert_allclose(w, expected)
    # an offset on a window edge counts once, in the window that ends there
    w = ens.prior_weights([15], ens.offsets_deg(12), 15)
    np.testing.assert_allclose(w * 13, [2] + [1] * 11)
    np.testing.assert_allclose(ens.uniform_weights(4), [0.25] * 4)


def test_burn_probability_and_brier_sum():
    arrival = np.array([[1.0, np.inf], [3.0, 2.0]])
    p = ens.burn_probability(arrival, np.array([0.25, 0.75]), 2.0)
    np.testing.assert_allclose(p, [0.25, 0.75])
    assert ens.brier_sse(p, np.array([1.0, 0.0])) == pytest.approx(0.5625 * 2)


def test_circle_rate_and_disc():
    start_ha = np.pi * 100**2 / 1e4
    areas = np.pi * np.array([150.0, 200.0, 900.0]) ** 2 / 1e4
    assert ens.circle_rate([1.0, 2.0, 60.0], areas, start_ha, 51) == pytest.approx(50.0)
    assert np.isnan(ens.circle_rate([0.0], [start_ha], start_ha, 51))
    pts = np.array([[0.0, 0.0], [150.0, 0.0], [0.0, 151.0]])
    np.testing.assert_array_equal(ens.circle_burned(pts, (0.0, 0.0), np.pi * 100**2, 50.0, 1.0), [1, 1, 0])


def test_edge_flag_needs_more_than_the_share_of_weight():
    w = np.array([0.1, 0.2, 0.7])
    assert not ens.edge_flag(w, np.array([True, False, False]), 0.1)
    assert ens.edge_flag(w, np.array([False, True, False]), 0.1)


def test_reliability_weighs_each_fire_the_same():
    h1 = ens.fire_histogram(np.array([0.05, 0.05, 0.95, 0.0]), np.array([0, 1, 1, 1]))
    h2 = ens.fire_histogram(np.array([0.05]), np.array([0]))
    r = ens.reliability([h1, h2])
    t = r["table"]
    assert t.loc[0, "weight"] == pytest.approx(5 / 3)
    assert t.loc[0, "mean_p"] == pytest.approx(0.05)
    assert t.loc[0, "observed_share"] == pytest.approx(0.2)
    assert t.loc[9, "observed_share"] == pytest.approx(1.0)
    assert r["ece"] == pytest.approx((5 / 3 * 0.15 + 1 / 3 * 0.05) / 2)
    assert ens.zero_burned_share(np.array([0.05, 0.0]), np.array([0, 1])) == 1.0
    # a probability on a bin edge falls in the bin that ends there
    assert ens.fire_histogram(np.array([0.1, 0.3]), np.array([0, 0]))[[0, 2], 0].tolist() == [0.5, 0.5]


def test_weighted_quantiles_and_arrival_coverage():
    v = np.array([[5.0], [1.0], [3.0]])
    w = np.array([0.2, 0.5, 0.3])
    assert [ens.weighted_quantile(v, w, q)[0] for q in (0.1, 0.5, 0.6, 0.9)] == [1.0, 1.0, 3.0, 5.0]
    arrival = np.array([[0.5, 9.0, 0.0], [np.inf, 9.5, 0.0]])
    first, last = np.array([0.0, 2.0, 0.0]), np.array([1.0, 4.0, 0.0])
    c = ens.arrival_coverage(arrival, np.array([0.5, 0.5]), first, last, np.ones(3, bool), (0.1, 0.9))
    assert c == {"coverage": 0.5, "points": 2}  # the start point is not counted; the second is reached too late


def test_band_passes_take_the_first_pass_of_each_band():
    assert ens.band_passes(np.array([0, 2, 5, 8, 20]), [[0, 3], [3, 9], [9, 15], [15, 27]]) == {0: 1, 3: 2, 15: 4}


def _tiny_fire():
    """Four points on a line, 1 m apart; the start holds the first; members era5, 0 and 180 degrees, factor 1."""
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    return {"arrival_h": np.array([[0, 1, np.inf, np.inf], [0, 0.5, 1, np.inf], [0, np.inf, np.inf, np.inf]], float),
            "rate_factor": np.array([1.0, 1.0, 1.0]), "wind": np.array(["era5", "0.0", "180.0"]), "points": pts,
            "first": np.array([0.0, 0.0, np.nan, np.nan]), "last": np.array([0.0, 1.0, np.nan, np.nan]),
            "known": np.ones(4, bool), "inner": np.ones(4, bool), "start": np.array([1, 0, 0, 0], bool),
            "outline": np.array([1, 1, 1, 0], bool), "pass_h": np.array([0.0, 1.0]),
            "start_centroid": np.array([0.0, 0.0]), "start_m2": np.pi}


def test_score_fire_against_hand_computed_brier_sums():
    d = _tiny_fire()
    offsets = np.array([0.0, 180.0])
    edge = {(1.0, w, 1): False for w in ("era5", "0.0", "180.0")}
    rows, rel, cover = ens.score_fire(d, edge, {"uniform": np.array([0.5, 0.5])}, offsets, 1.0, None, [[0, 3]], 0.1,
                                      (0.1, 0.9))
    s = pd.DataFrame(rows).set_index(["overpass", "forecast"])["sse"]
    assert s[("1", "uniform")] == pytest.approx(0.5)
    assert s[("1", "era5_run")] == pytest.approx(0.0)
    assert s[("1", "no_spread")] == pytest.approx(1.0)
    assert s[("1", "circle")] == pytest.approx(1.0)  # radius 1 + 1 m/h x 1 h holds the first three points
    assert s[("effis_outline", "uniform")] == pytest.approx(0.5)
    assert s[("effis_outline", "era5_run")] == pytest.approx(1.0)
    assert s[("effis_outline", "no_spread")] == pytest.approx(2.0)
    assert s[("effis_outline", "circle")] == pytest.approx(0.0)
    hist, zero = rel[(1.0, "uniform", "band_0")]
    assert hist[4].tolist() == pytest.approx([1.0, 0.5, 0.5])  # two cells at P = 0.5, one burned; the start left out
    assert zero == 0.0
    assert cover == [{"factor": 1.0, "forecast": "uniform", "coverage": 1.0, "points": 1}]


def test_score_fire_skips_a_factor_with_a_failed_member():
    d = _tiny_fire()
    d["arrival_h"][1, :] = np.nan
    edge = {(1.0, w, 1): False for w in ("era5", "0.0", "180.0")}
    rows, rel, cover = ens.score_fire(d, edge, {"uniform": np.array([0.5, 0.5])}, np.array([0.0, 180.0]), 1.0, None,
                                      [[0, 3]], 0.1, (0.1, 0.9))
    assert rows == [] and rel == {} and cover == []


def _scores(sse_ens, sse_ref, edge, band="band_0"):
    rows = []
    for i, (a, b, e) in enumerate(zip(sse_ens, sse_ref, edge, strict=True)):
        rows.append({"effis_id": str(i), "band": band, "forecast": "prior", "sse": a, "at_edge": e})
        for ref in ens.REFERENCES:
            rows.append({"effis_id": str(i), "band": band, "forecast": ref, "sse": b, "at_edge": False})
    return pd.DataFrame(rows)


def test_answers_need_more_than_half_of_the_fires_in_every_comparable_band():
    hist = [ens.fire_histogram(np.array([0.5, 0.5]), np.array([1, 0]))]
    s = pd.concat([_scores([1, 1, 3], [2, 2, 2], [False] * 3),  # 2 of 3 wins
                   _scores([3, 3, 1], [2, 2, 2], [False] * 3, "band_3")])  # 1 of 3
    a = ens.answers(s, {"band_0": hist, "band_3": hist}, "prior", ["band_0", "band_3"], [], 0.1, [0.1])["answers"]
    assert a["beats_no_spread"] is False and a["bands_compared"] == ["band_0", "band_3"]
    assert a["reliable"]["0.1"] is True
    # the losing band is at the edge in 2 of 3 fires: not comparable, so only band_0 is judged
    s = pd.concat([_scores([1, 1, 3], [2, 2, 2], [False] * 3),
                   _scores([3, 3, 1], [2, 2, 2], [True, True, False], "band_3")])
    a = ens.answers(s, {"band_0": hist}, "prior", ["band_0", "band_3"], [], 0.1, [0.1])["answers"]
    assert a["beats_no_spread"] is True and a["bands_compared"] == ["band_0"]
    # ties are not wins
    a = ens.answers(_scores([2, 2, 2], [2, 2, 2], [False] * 3), {}, "prior", ["band_0"], [], 0.1, [0.1])["answers"]
    assert a["beats_no_spread"] is False


def test_control_compares_the_era5_member_with_the_d072_runs(tmp_path):
    from chehili.cli import _ensemble_control

    fires = pd.DataFrame({"effis_id": ["7"], "first_seen_utc": [pd.Timestamp("2020-07-01", tz="UTC")]})
    base = {"effis_id": "7", "fuel": "map", "live_moisture": "L2"}
    table = pd.DataFrame([{**base, "rate_factor": 0.18, "wind": "era5", "overpass": 1, "simulated_ha": 10.00001,
                           "reached_edge": False},
                          {**base, "rate_factor": 0.18, "wind": "0.0", "overpass": 1, "simulated_ha": 99.0,
                           "reached_edge": True},
                          {**base, "rate_factor": 1.0, "wind": "era5", "overpass": 1, "simulated_ha": 50.0,
                           "reached_edge": False}])
    cal = pd.DataFrame([{**base, "rate_factor": 0.18, "overpass": "1", "simulated_ha": 10.0, "reached_edge": False}])
    cal.to_csv(tmp_path / "cal.csv", index=False)
    c = _ensemble_control(table, {"2020": 0.18}, fires, tmp_path / "cal.csv")
    assert c["passed"] and c["passes"] == 1 and c["checked_fires"] == ["7"]
    table.loc[0, "reached_edge"] = True
    assert not _ensemble_control(table, {"2020": 0.18}, fires, tmp_path / "cal.csv")["passed"]
