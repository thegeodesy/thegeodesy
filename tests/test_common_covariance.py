"""Exact common errors must not introduce random contrasts."""

import numpy as np
import pytest

from thegeodesy.analysis import covariance_factor


@pytest.mark.parametrize("size", [3, 5])
def test_exact_common_covariance(size):
    covariance = np.ones((size, size))
    factor = covariance_factor(covariance).toarray()
    assert factor.shape == covariance.shape
    np.testing.assert_array_equal(factor @ factor.T, covariance)
    np.testing.assert_array_equal(np.diff(factor, axis=0), 0)
