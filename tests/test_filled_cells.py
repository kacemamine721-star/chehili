"""Mask of the cells filled after clouds (D-098), synthetic arrays only."""

import numpy as np
import pytest

from chehili.data.gee import FILLED_BANDS, filled_flags


def test_bits_become_one_flag_per_layer():
    bits = np.array([[0, 1, 2, 15]], "float32")  # nothing, lst_day only, ndvi only, all four filled
    cube = np.ones((len(FILLED_BANDS), 1, 4), "float32")
    cube[0, 0, 3] = np.nan  # no value in the cube: neither filled nor observed
    got = filled_flags(bits, cube)
    assert got.dtype == np.uint8
    np.testing.assert_array_equal(got[:, 0], [[0, 1, 0, 255], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 1]])
    with pytest.raises(ValueError, match="without a flag"):
        filled_flags(np.array([[np.nan, 0, 0, 0]], "float32"), cube)
