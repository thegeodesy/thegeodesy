"""Independent low-degree controls for latitude-dependent ring multipliers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy.numerics import Harmonics, grid_synthesis


def test_weighted_rings_direct_polynomials():
    phi = np.array([-np.pi / 2, -0.34, 0.7, np.pi / 2, -0.34])
    lam = 0.31 + 2 * np.pi * np.arange(8) / 7  # repeated meridian
    c = np.array([1.0, -2.0, 3.0, 4.0, -5.0, 6.0])
    s = np.array([0.0, 0.0, 7.0, 0.0, -8.0, 9.0])
    w = np.array([[1, 0, -2], [2, -1, 3], [0, 4, -2], [1, 2, 0], [3, 0, 1.0]])
    t = np.sin(phi)[:, None]
    q = np.cos(phi)[:, None]
    first = np.sqrt(3) * (c[1] * t + q * (c[2] * np.cos(lam) + s[2] * np.sin(lam)))
    second = (
        np.sqrt(5) / 2 * (3 * t * t - 1) * c[3]
        + np.sqrt(15) * t * q * (c[4] * np.cos(lam) + s[4] * np.sin(lam))
        + np.sqrt(15) / 2 * q * q * (c[5] * np.cos(2 * lam) + s[5] * np.sin(2 * lam))
    )
    field = Harmonics(c, s)
    expected = w[:, :1] * c[0] + w[:, 1:2] * first + w[:, 2:3] * second
    # A few dozen binary64 operations on terms of size <100.
    for block_size in (1, 2, 64):
        actual = grid_synthesis(
            field, phi, lam, degree_weights=w, block_size=block_size
        )
        assert_allclose(actual, expected, rtol=0, atol=1e-13)
        assert_array_equal(actual[:, 0], actual[:, -1])
    actual = grid_synthesis(field, phi, lam, degree_weights=w[1])
    assert_allclose(
        actual, w[1, 0] * c[0] + w[1, 1] * first + w[1, 2] * second, atol=1e-13, rtol=0
    )
    assert_array_equal(
        grid_synthesis(field, phi, lam),
        grid_synthesis(field, phi, lam, degree_weights=np.ones(3)),
    )


def test_singleton_and_invalid_weights():
    field = Harmonics([2], [0])
    assert_array_equal(grid_synthesis(field, [0.4], [0.2], degree_weights=[[3]]), [[6]])
    for invalid in ([[1, 2]], [[1], [2]], [np.nan]):
        with pytest.raises(ValueError):
            grid_synthesis(field, [0.4], [0.2], degree_weights=invalid)
    with pytest.raises(TypeError):
        grid_synthesis(field, [0.4], [0.2], degree_weights=np.ma.array([1], mask=True))


def test_extreme_degree_weights_preserve_finite_terms():
    longitude = 2 * np.pi * np.arange(3) / 3
    field = Harmonics([0, 1e300, 0], [0, 0, 0])
    # P10 = sqrt(3) sin(phi). Scaling P10 alone would round it to zero.
    small = grid_synthesis(field, [1e-30], longitude, degree_weights=[0, 1e-300])
    assert_allclose(small, np.sqrt(3) * 1e-30, atol=0, rtol=2e-15)

    field = Harmonics([0, 0, 0], [0, 0, 1e-308])
    # P11 = sqrt(3) at the equator. Its weighted value alone overflows.
    large = grid_synthesis(field, [0], longitude, degree_weights=[[0, 1.1e308]])
    expected = 1.1 * np.sqrt(3) * np.sin(longitude)
    assert_allclose(large[0], expected, atol=2e-15, rtol=0)
