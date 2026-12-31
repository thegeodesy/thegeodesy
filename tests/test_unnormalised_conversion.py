"""Independent factorial normalisation controls, including tiny coefficients."""

from decimal import Decimal, localcontext
from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size


def factor(n, m):
    with localcontext() as ctx:
        ctx.prec = 100
        return (
            Decimal((1 + (m > 0)) * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()


@pytest.mark.parametrize(
    "n,m,value", [(3, 1, 0.25), (180, 180, 1e-300), (220, 220, 1e-320)]
)
def test_representable_with_scaled_factor(n, m, value):
    i = harmonic_index(n, m)
    c, s = np.zeros((2, harmonic_size(n)))
    c[i], s[i] = value, -value
    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(Decimal.from_float(value) / factor(n, m)) * (-1) ** m
    obj = Harmonics.from_packed(c, s, normalisation="unnormalised", csphase=True)
    # At most n multiplications of binary64 ratios; independent factorial reference.
    assert_allclose(obj.cosine[i], expected, rtol=8e-14, atol=0)
    assert_allclose(obj.sine[i], -expected, rtol=8e-14, atol=0)
    raw = obj.packed(normalisation="unnormalised", csphase=True)
    assert_allclose(raw[0][i], value, rtol=8e-14, atol=np.nextafter(0.0, 1.0))
    assert_allclose(raw[1][i], -value, rtol=8e-14, atol=np.nextafter(0.0, 1.0))
    a = np.zeros((2, n + 1, n + 1))
    a[0, n, m], a[1, n, m] = value, -value
    sq = Harmonics.from_arrays(a, normalisation="unnormalised", csphase=True)
    assert_array_equal(sq.cosine, obj.cosine)
    assert_array_equal(
        sq.arrays(normalisation="unnormalised", csphase=True)[:, n, m],
        [raw[0][i], raw[1][i]],
    )


def test_zero_high_order_and_diagnostics():
    n = 360
    c, s = np.zeros((2, harmonic_size(n)))
    zero = Harmonics.from_packed(c, s, normalisation="unnormalised")
    assert_array_equal(zero.packed(normalisation="unnormalised"), [c, s])
    c[-1] = 1.0
    with pytest.raises(FloatingPointError, match="overflows"):
        Harmonics.from_packed(c, s, normalisation="unnormalised")
    with pytest.raises(FloatingPointError, match="underflows"):
        Harmonics(c, s).packed(normalisation="unnormalised")


@pytest.mark.parametrize("n", [360, 2190, 3660, 7300])
def test_sectorial_scale_without_standalone_float(n):
    from thegeodesy.numerics._coefficients import _unnormalised_scale

    mantissa, exponent = _unnormalised_scale(n)
    with localcontext() as ctx:
        ctx.prec = 100
        observed = Decimal.from_float(float(mantissa[-1])) * Decimal(2) ** int(
            exponent[-1]
        )
        expected = factor(n, n)
        # Each row product has at most n rounded square roots/divisions
        # and multiplications; 3e-12 is conservative through degree 7300.
        assert abs(observed / expected - 1) < Decimal("3e-12")


def test_raw_values_below_binary64_range():
    n = 359
    c, s = np.zeros((2, harmonic_size(n)))
    ce, se = np.zeros((2, c.size), dtype=np.int32)
    c[-1], s[-1], ce[-1], se[-1] = 0.75, -0.5, -2900, -2870
    field = Harmonics.from_packed(
        c, s, normalisation="unnormalised", csphase=True, exponents=(ce, se)
    )
    with localcontext() as ctx:
        ctx.prec = 100
        scale = -factor(n, n)
        expected = [
            float(Decimal("0.75") * Decimal(2) ** -2900 / scale),
            float(Decimal("-0.5") * Decimal(2) ** -2870 / scale),
        ]
    # Odd phase, separate binary exponents and a factor spanning two strips.
    assert_allclose([field.cosine[-1], field.sine[-1]], expected, rtol=2e-13, atol=0)


def test_exponent_validation():
    def convert(exponents, basis="unnormalised"):
        return Harmonics.from_packed([1], [0], normalisation=basis, exponents=exponents)

    for bad in (([0],), ([0], [0, 0]), ([2**32], [0])):
        with pytest.raises(ValueError):
            convert(bad)
    for bad in (([0.5], [0]), ([0], [False]), (np.ma.array([0], mask=True), [0])):
        with pytest.raises(TypeError):
            convert(bad)
    with pytest.raises(ValueError, match="unnormalised"):
        convert(([0], [0]), "4pi")
    with pytest.raises(TypeError, match="normalisation"):
        convert(None, np.array(["unnormalised"]))
    for power in (-2000, 2000):
        with pytest.raises(FloatingPointError, match="degree 0"):
            convert(([power], [0]))
