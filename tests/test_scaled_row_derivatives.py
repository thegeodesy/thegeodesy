"""Derivative controls independent of the scaled recurrence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.numerics import associated_legendre
from thegeodesy.numerics._legendre import _extended_rows, _scaled_east, _scaled_north


def test_polynomial_derivatives_and_zero_crossing():
    phi = np.array(
        [-np.pi / 2, -np.pi / 2 + 1e-9, -0.3, 0.0, 0.3, np.pi / 2 - 1e-9, np.pi / 2]
    )
    t = np.sin(phi)
    c = np.where(abs(phi) == np.pi / 2, 0, np.cos(phi))
    _, p, north, east = list(_extended_rows(2, phi, gradient=True))[-1]
    # P20=sqrt(5)(3t²-1)/2, P21=sqrt(15)tc, P22=sqrt(15)c²/2.
    expected = np.stack(
        (3 * np.sqrt(5) * t * c, np.sqrt(15) * (c * c - t * t), -np.sqrt(15) * t * c),
        axis=-1,
    )
    regular = np.stack((np.zeros_like(t), np.sqrt(15) * t, np.sqrt(15) * c), axis=-1)
    assert_allclose(north, expected, rtol=5e-15, atol=4e-15)
    assert_allclose(east, regular, rtol=5e-15, atol=4e-15)
    assert p[3, 1] == 0
    # At the poles the order-one north/east terms of y/r and x/r
    # rotate back to a common Cartesian horizontal gradient.
    for sign in (-1, 1):
        for lam in (0.0, np.pi / 2, 0.7):
            _, _, d, e = list(
                _extended_rows(1, np.array(sign * np.pi / 2), gradient=True)
            )[-1]
            northaxis = -sign * np.array([np.cos(lam), np.sin(lam), 0])
            eastaxis = np.array([-np.sin(lam), np.cos(lam), 0])
            grad = (
                d[1] * np.cos(lam) * northaxis - e[1] * np.sin(lam) * eastaxis
            ) / np.sqrt(3)
            assert_allclose(grad, [1, 0, 0], rtol=0, atol=3e-15)


def test_derivative_recovers_value_below_output_range():
    # Synthetic adjacent order value 2^-1076 rounds to zero; a degree
    # multiplier recovers a representable subnormal derivative.
    n = 128
    p = np.zeros(n + 1)
    ex = np.zeros(n + 1, dtype=np.int64)
    p[64], ex[64] = 0.5, -1075
    assert np.ldexp(p[64], ex[64]) == 0
    north = _scaled_north(n, p, ex)
    assert north[63] > 0 and north[65] < 0
    assert north[63] == np.ldexp(0.25 * np.sqrt((n - 63) * (n + 64)), -1075)
    prev = np.zeros(n)
    prev[64] = 0.5
    east = _scaled_east(n, prev, ex[:-1])
    assert east[65] > 0
    with pytest.raises(ValueError, match="2190"):
        associated_legendre(2191, 0.0)
