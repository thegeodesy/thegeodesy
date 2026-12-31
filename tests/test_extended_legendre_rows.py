"""Independent high-degree turning-order and polar controls of private rows."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from numpy.testing import assert_allclose
from test_turning_order_controls import gegenbauer_reference

from thegeodesy.numerics import associated_legendre
from thegeodesy.numerics._legendre import _extended_rows


def test_dynamic_turning_orders_and_symmetry():
    phi = np.arccos(1 / np.e)
    targets = (2190, 3660, 5540, 7300)
    seeds = {round(n / np.e) for n in targets if n >= 3660}
    for n, p, _, _ in _extended_rows(
        max(targets), np.array([phi, -phi]), gradient=False
    ):
        if n in seeds:
            assert abs(p[0, n]) < np.finfo(float).tiny
        if n not in targets:
            continue
        m = round(n / np.e)
        a = gegenbauer_reference(n, m, np.sin(phi), 3000)
        b = gegenbauer_reference(n, m, np.sin(phi), 6000)
        with localcontext() as ctx:
            ctx.prec = 80
            assert abs(a - b) < abs(b) * Decimal("1e-40")
        # Binary64 angular rounding and O(n) recurrence operations,
        # allow 5e-10 relative or 2e-11 absolute near zero.
        assert_allclose(p[0, m], float(b), rtol=5e-10, atol=2e-11)
        assert_allclose(p[1, m], (-1) ** (n - m) * float(b), rtol=5e-10, atol=2e-11)
        # Addition theorem (independent of latitude and phase).
        assert_allclose(np.sum(p * p, axis=-1), 2 * n + 1, rtol=2e-10, atol=0)


def test_polar_limits_and_public_guard():
    phi = np.array(
        [np.pi / 2, -np.pi / 2, np.pi / 2 - 1e-8, np.pi / 2 - 1e-4, -np.pi / 2 + 1e-4]
    )
    n = 0
    for n, p, north, east in _extended_rows(7300, phi, gradient=True):
        if n in (1, 3660, 5540, 7300):
            expected = np.sqrt(2 * n + 1)
            assert_allclose(p[:2, 0], [expected, (-1) ** n * expected], rtol=3e-15)
            assert_allclose(p[:2, 1:], 0, rtol=0, atol=0)
            limit = np.sqrt((2 * n + 1) * n * (n + 1) / 2)
            assert_allclose(east[:2, 1], [limit, (-1) ** (n - 1) * limit], rtol=5e-15)
            assert_allclose(north[:2, 1], [-limit, (-1) ** (n - 1) * limit], rtol=5e-15)
            d = np.cos(phi[2]) ** 2 / (1 + abs(np.sin(phi[2])))
            # Taylor first neglected quadratic term is retained here.
            ref = expected * (
                1 - n * (n + 1) * d / 2 + (n - 1) * n * (n + 1) * (n + 2) * d * d / 16
            )
            assert_allclose(p[2, 0], ref, rtol=3e-15)
            # The addition theorem and its two directional derivatives
            # give latitude-independent norms even outside the Taylor cap.
            norm = 2 * n + 1
            for row, scale in (
                (p, norm),
                (north, norm * n * (n + 1) / 2),
                (east, norm * n * (n + 1) / 2),
            ):
                assert_allclose(np.sum(row**2, axis=-1), scale, rtol=2e-10, atol=0)
    assert n == 7300
    with pytest.raises(ValueError, match="2190"):
        associated_legendre(2191, 0.0)
