import numpy as np
import pytest

from chehili.danger.fwi import fwi_series

# Van Wagner and Pickett (1985) sample run, 13-16 April: t, rh, wind, rain -> FFMC, DMC, DC, ISI, BUI, FWI
PUBLISHED = [
    ((17.0, 42, 25, 0.0), (87.7, 8.5, 19.0, 10.9, 8.5, 10.1)),
    ((20.0, 21, 25, 2.4), (86.2, 10.4, 23.6, 8.8, 10.4, 9.3)),
    ((8.5, 40, 17, 0.0), (87.0, 11.8, 26.1, 6.5, 11.7, 7.6)),
    ((6.5, 25, 6, 0.0), (88.8, 13.2, 28.2, 4.9, 13.1, 6.2)),
]


def test_published_sample_run():
    x = np.array([a for a, _ in PUBLISHED], dtype=float)
    out = fwi_series(*x.T, months=[4] * len(x))
    got = np.column_stack([out[k] for k in ("ffmc", "dmc", "dc", "isi", "bui", "fwi")])
    np.testing.assert_allclose(got, np.array([b for _, b in PUBLISHED]), atol=0.1)


def test_gap_is_not_bridged_and_cells_are_independent():
    t = np.full((5, 2), 30.0)
    t[2, 0] = np.nan
    out = fwi_series(t, np.full((5, 2), 20.0), np.full((5, 2), 20.0), np.zeros((5, 2)), months=[7] * 5)
    for k, v in out.items():
        assert np.isnan(v[2:, 0]).all(), k
        assert np.isfinite(v[:, 1]).all(), k


def test_negative_rain_is_refused():
    with pytest.raises(ValueError):
        fwi_series([20.0], [50.0], [10.0], [-1.0], months=[7])
