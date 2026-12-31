"""Selected high-order control via the differentiated generating function."""

from decimal import Decimal, localcontext
from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.numerics import associated_legendre, harmonic_index
from thegeodesy.numerics._legendre import _extended_rows


def gegenbauer_reference(n, m, x, precision):
    # d^m P_n/dx^m=(2m-1)!! C_(n-m)^(m+1/2)(x).
    # Evaluate the finite generating-function coefficient by its explicit
    # alternating polynomial, not the associated-function recurrence.
    with localcontext() as ctx:
        ctx.prec = precision
        x = Decimal.from_float(float(x))
        d = n - m
        alpha = Decimal(m) + Decimal("0.5")
        poch = Decimal(1)
        for k in range(d):
            poch *= alpha + k
        term = poch * (2 * x) ** d / Decimal(factorial(d))
        total = term
        for k in range(d // 2):
            term *= -Decimal((d - 2 * k) * (d - 2 * k - 1)) / (
                4 * x * x * (k + 1) * (alpha + d - k - 1)
            )
            total += term
        derivative = Decimal(factorial(2 * m)) / Decimal(2**m * factorial(m))
        scale = (
            Decimal((1 + (m > 0)) * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()
        return +(total * derivative * (1 - x * x) ** (Decimal(m) / 2) * scale)


@pytest.mark.parametrize("n,m,precision", [(60, 22, 100), (2190, 806, 1000)])
def test_selected_turning_order(n, m, precision):
    phi = np.arccos(1 / np.e)
    x = np.sin(phi)
    p = gegenbauer_reference(n, m, x, precision)
    ref = gegenbauer_reference(n, m, x, precision * 2)
    with localcontext() as ctx:
        ctx.prec = 80
        assert abs(p - ref) < abs(ref) * Decimal("1e-40")
    got = associated_legendre(n, phi).values[harmonic_index(n, m)]
    # Binary64 argument rounding is amplified with n,m; fixed mixed
    # tolerance well below 1e-9, independent of observed result.
    print(
        f"degree={n}, order={m}, value={got:.17g}, reference={ref:.25g}, abs error={abs(got - float(ref)):.6g}"
    )
    np.testing.assert_allclose(got, float(ref), rtol=2e-10, atol=2e-12)


def test_degree_rejected_before_allocation():
    with pytest.raises(ValueError, match="2190"):
        associated_legendre(2191, 0.0)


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
