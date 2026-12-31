"""Selected high-order control via the differentiated generating function."""

from decimal import Decimal, localcontext
from math import factorial

import numpy as np
import pytest

from thegeodesy.numerics import associated_legendre, harmonic_index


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
