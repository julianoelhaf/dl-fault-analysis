"""Archived operand precision, with no fitting or external data."""
import numpy as np
import pytest
from dl_fault_analysis.controls import standardize_block


def test_precision_in_strided_view():
    data = np.array([[1., 2., 99.], [1., 4., 98.]], dtype=np.float32)
    mean = np.array([1. + 2.**-26, 1.])
    scale = np.array([1., 2.])
    orig = data.copy()
    standardize_block(data[:, :2], mean, scale)
    np.testing.assert_array_equal(data, [[0., .5, 99.], [0., 1.5, 98.]])
    assert mean[0] > 1
    orig[:, :2] -= mean
    assert orig[0, 0] != data[0, 0]


@pytest.mark.parametrize("scale", [0., -1., np.nan, np.inf, 1e-60])
def test_bad_scale(scale):
    with pytest.raises(ValueError):
        standardize_block(np.ones((2, 1), dtype=np.float32), [0.], [scale])
