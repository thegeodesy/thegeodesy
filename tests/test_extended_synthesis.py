from decimal import Decimal as D
from decimal import localcontext
from math import acos, cos, factorial, pi, sin

import numpy as np
import pytest

from thegeodesy.numerics import (
    Harmonics,
    associated_legendre,
    synthesis,
    synthesis_adjoint,
)


def _basis(n, m, phi):
    if m and abs(phi) == pi / 2:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 75
        x = D(sin(phi))
        y = D(cos(phi))
        a = (
            D(1)
            if m == 0
            else (D(2 * (2 * m + 1)) * D(factorial(2 * m))).sqrt()
            / D(2) ** m
            / D(factorial(m))
            * y**m
        )
        if n == m:
            return float(a)
        b = D(2 * m + 3).sqrt() * x * a
        for j in range(m + 2, n + 1):
            aa = (D(4 * j * j - 1) / D(j * j - m * m)).sqrt()
            bb = (
                D((2 * j + 1) * ((j - 1) ** 2 - m * m))
                / D((2 * j - 3) * (j * j - m * m))
            ).sqrt()
            a, b = b, aa * x * b - bb * a
        return float(b)


@pytest.mark.parametrize("n", [2190, 2191, 2250])
def test_scalar(n):
    c = np.zeros((n + 1) * (n + 2) // 2)
    s = c.copy()
    modes = [
        (0, 0, 1.0, 0.0),
        (n, 0, 1e-4, 0.0),
        (n, 827, 2e-4, 1e-4),
        (n, 828, -3e-4, 2e-4),
        (n, 829, 2e-4, -1e-4),
        (n, n, 1e-4, -1e-4),
    ]
    for k, m, v, w in modes:
        i = k * (k + 1) // 2 + m
        c[i] = v
        s[i] = w
    h = Harmonics(c, s)
    phi = np.array(
        [
            0.0,
            1e-15,
            0.2,
            -0.2,
            0.6,
            -0.6,
            pi / 2,
            -pi / 2,
            pi / 2 - 1e-7,
            -pi / 2 + 1e-7,
            acos(828 / n),
            -acos(828 / n),
        ]
    )
    lam = np.linspace(0.13, 2.0, len(phi))
    expected = np.array(
        [
            sum(
                _basis(k, m, p) * (v * cos(m * longitude) + w * sin(m * longitude))
                for k, m, v, w in modes
            )
            for p, longitude in zip(phi, lam, strict=True)
        ]
    )
    for block in (3, 12):
        result = synthesis(h, phi, lam, extended_degree=True, block_size=block)
        np.testing.assert_allclose(result, expected, atol=3e-11, rtol=0)
    if n > 2190:
        with pytest.raises(ValueError):
            synthesis(h, phi, lam)
        with pytest.raises(ValueError):
            associated_legendre(n, 0.0)
        with pytest.raises(ValueError):
            synthesis_adjoint([1.0], n, [0.0], [0.0])
    for kw in (dict(gradient=True), dict(degree_weights=np.ones(n + 1))):
        with pytest.raises(ValueError):
            synthesis(h, phi, lam, extended_degree=True, **kw)
    with pytest.raises(ValueError):
        synthesis(h, [], [], extended_degree=True)


def test_boundary():
    n = 2251
    c = np.zeros((n + 1) * (n + 2) // 2)
    with pytest.raises(ValueError, match="2250"):
        synthesis(Harmonics(c, c), 0.0, 0.0, extended_degree=True)


def test_opposite_zonal_terms_at_the_poles():
    n = 2250
    c = np.zeros((n + 1) * (n + 2) // 2)
    c[0] = -np.sqrt(2 * n + 1)
    c[-n - 1] = 1.0
    field = Harmonics(c, np.zeros_like(c))
    values = synthesis(field, [[pi / 2, -pi / 2]], 0, extended_degree=True)
    assert values.shape == (1, 2)
    np.testing.assert_allclose(values, 0, atol=2e-14)


def test_explicit_opt_in():
    field = Harmonics([1], [0])
    with pytest.raises(TypeError, match="extended_degree"):
        synthesis(field, 0, 0, extended_degree=1)
