"""Independent polynomial and signed packing controls through degree three."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import roots_legendre

from thegeodesy.numerics import (
    Harmonics,
    associated_legendre,
    harmonic_index,
    harmonic_size,
    synthesis,
)

# At degree 3 term magnitudes are O(1), so allow 64 eps for polynomial
# evaluation, trig and several float64 products, without relative relaxation.
ATOL = 64 * np.finfo(float).eps


def polynomials(phi):
    s, c = np.sin(phi), np.cos(phi)
    return np.stack(
        [
            np.ones_like(s),
            np.sqrt(3) * s,
            np.sqrt(3) * c,
            np.sqrt(5) * (3 * s * s - 1) / 2,
            np.sqrt(15) * s * c,
            np.sqrt(15) * c * c / 2,
            np.sqrt(7) * (5 * s**3 - 3 * s) / 2,
            np.sqrt(21 / 8) * (5 * s * s - 1) * c,
            np.sqrt(105) * s * c * c / 2,
            np.sqrt(35 / 8) * c**3,
        ],
        axis=-1,
    )


def compare(actual, expected):
    print("max abs error", np.max(np.abs(actual - expected)))
    assert_allclose(actual, expected, rtol=0, atol=ATOL)


def test_packing_bijection_and_zonal_sine():
    pairs = [(n, m) for n in range(4) for m in range(n + 1)]
    assert harmonic_size(3) == len(pairs) == 10
    assert [harmonic_index(n, m) for n, m in pairs] == list(range(10))
    tables = np.zeros((2, 4, 4))
    for j, (n, m) in enumerate(pairs):
        tables[0, n, m] = j + 1
        tables[1, n, m] = -(j + 1) if m else 0
    f = Harmonics.from_arrays(tables)
    np.testing.assert_array_equal(f.cosine, np.arange(1, 11))
    np.testing.assert_array_equal(f.sine, [0, 0, -3, 0, -5, -6, 0, -8, -9, -10])
    tables[1, 3, 0] = 1
    with pytest.raises(ValueError, match="Order-zero"):
        Harmonics.from_arrays(tables)
    with pytest.raises(ValueError):
        harmonic_index(2, 3)


@pytest.mark.parametrize(
    "phi", [np.array([-0.83, 0.0, 0.57]), np.array([-np.pi / 2, np.pi / 2])]
)
def test_explicit_polynomials_and_signed_modes(phi):
    lam = np.linspace(-0.83, 0.91, len(phi))
    expected = polynomials(phi)
    compare(associated_legendre(3, phi).values, expected)
    for n in range(4):
        for m in range(n + 1):
            j = n * (n + 1) // 2 + m
            c, s = np.zeros((2, 10))
            c[j] = -0.75
            if m:
                s[j] = 0.625
            f = Harmonics(c, s)
            target = expected[:, j] * (c[j] * np.cos(m * lam) + s[j] * np.sin(m * lam))
            compare(synthesis(f, phi, lam), target)
            reverse = f.arrays(csphase=True)
            factor = (-1) ** m
            compare(reverse[:, n, m], np.array([c[j], s[j]]) * factor)
            recovered = Harmonics.from_arrays(reverse, csphase=True)
            compare(recovered.cosine, c)
            compare(recovered.sine, s)


def test_quadrature_secondary_normalisation():
    x, w = roots_legendre(4)
    phi = np.arcsin(x)
    lam = np.arange(7) * 2 * np.pi / 7 + 0.37
    p = polynomials(phi)
    orders = np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3])
    c = p[:, None, :] * np.cos(lam[None, :, None] * orders)
    s = p[:, None, :] * np.sin(lam[None, :, None] * orders)
    a = np.concatenate([c, s[:, :, orders > 0]], axis=-1).reshape(-1, 16)
    compare(a.T @ (a * np.repeat(w / 14, 7)[:, None]), np.eye(16))
