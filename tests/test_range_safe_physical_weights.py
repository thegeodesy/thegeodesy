"""Independent extreme radial and sectorial degree controls."""

from decimal import Decimal, localcontext
from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.gravity import harmonic_field
from thegeodesy.numerics import Harmonics, harmonic_size


def evaluate(c, s, phi, r, a, gm, selected=True):
    return harmonic_field(
        Harmonics(c, s),
        phi * u.rad,
        0 * u.rad,
        r * u.m,
        gm=gm * u.m**3 / u.s**2,
        reference_radius=a * u.m,
        quantities=("potential", "vector", "radial_second") if selected else None,
    )


def test_large_radial_power_recovered():
    n = 180
    c, s = np.zeros((2, harmonic_size(n)))
    c[-1] = 1e-300
    # r=1, a=100: power 1e360 would overflow alone, finite weighted field.
    f = evaluate(c, s, 0, 1, 100, 1)
    with localcontext() as ctx:
        ctx.prec = 100
        p = (Decimal(2 * (2 * n + 1)) * Decimal(factorial(2 * n))).sqrt() / Decimal(
            2**n * factorial(n)
        )
        expected = float(Decimal.from_float(c[-1]) * Decimal(100) ** n * p)
    assert_allclose(f.potential.magnitude, expected, rtol=2e-13)
    assert_allclose(f.outward.magnitude, -(n + 1) * expected, rtol=2e-13)
    assert_allclose(f.radial_second.magnitude, (n + 1) * (n + 2) * expected, rtol=2e-13)
    assert_allclose(
        evaluate(c, s, 0, 1, 100, 1, False).potential.magnitude, expected, rtol=2e-13
    )
    c[-1] = 1
    with pytest.raises(FloatingPointError):
        evaluate(c, s, 0, 1, 100, 1)


def test_scaled_sectorial_below_float_range():
    n = 1080
    c, s = np.zeros((2, harmonic_size(n)))
    c[-1] = 1
    # A tiny sectorial basis (cos(phi)^n) and amplifying radial weight.
    phi = np.arccos(0.4)
    r, a = 1.0, 2.5
    f = evaluate(c, s, phi, r, a, 1)
    with localcontext() as ctx:
        ctx.prec = 100
        sectorial = (
            Decimal(2 * (2 * n + 1)) * Decimal(factorial(2 * n))
        ).sqrt() / Decimal(2**n * factorial(n))
        expected = float(
            sectorial * (Decimal.from_float(np.cos(phi)) * Decimal.from_float(a)) ** n
        )
    assert_allclose(f.potential.magnitude, expected, rtol=2e-12)
    assert_allclose(f.north.magnitude, -n * np.tan(phi) * expected, rtol=2e-12)
    assert_allclose(f.radial_second.magnitude, (n + 1) * (n + 2) * expected, rtol=2e-12)


def _gegenbauer(k, order, t):
    # Explicit coefficient expansion of (1-2tz+z²)^(-order-1/2).
    # Starting from the leading term, ratio of successive coefficients
    # avoids integer factorials inside the summation.
    lam = Decimal(order) + Decimal("0.5")
    rising = Decimal(1)
    for j in range(k):
        rising *= lam + j
    term = rising * (2 * t) ** k / Decimal(factorial(k))
    total = term
    for j in range(k // 2):
        term *= -Decimal((k - 2 * j) * (k - 2 * j - 1)) / (
            (j + 1) * (lam + k - j - 1) * (2 * t) ** 2
        )
        total += term
    return total


def _transition_reference(n, m, phi, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        t = Decimal.from_float(float(np.sin(phi)))
        c = Decimal.from_float(float(np.cos(phi)))
        norm = (
            Decimal(2 * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()
        factor = norm * Decimal(factorial(2 * m)) / Decimal(2**m * factorial(m))
        poly = _gegenbauer(n - m, m, t)
        derivative = Decimal(2 * m + 1) * _gegenbauer(n - m - 1, m + 1, t)
        return factor * c**m * poly, factor * (
            -m * t * c ** (m - 1) * poly + c ** (m + 1) * derivative
        )


def test_transition_order_below_reference():
    n, m = 2190, 806
    c, s = np.zeros((2, harmonic_size(n)))
    c[n * (n + 1) // 2 + m] = 2e-6
    phi = float(np.arccos(1 / np.e))
    a, r = 6378137.0, 6377637.0
    gm = 3.986004418e14
    p, d = _transition_reference(n, m, phi, 1000)
    p2, d2 = _transition_reference(n, m, phi, 2000)
    with localcontext() as ctx:
        ctx.prec = 100
        assert abs(p / p2 - 1) < Decimal("1e-90")
        assert abs(d / d2 - 1) < Decimal("1e-90")
        rad = Decimal.from_float(r)
        weight = (
            Decimal.from_float(gm)
            / rad
            * (Decimal.from_float(a) / rad) ** n
            * Decimal.from_float(2e-6)
        )
        expected = [
            float(weight * p2),
            float(-(n + 1) * weight * p2 / rad),
            float(weight * d2 / rad),
            float((n + 1) * (n + 2) * weight * p2 / rad**2),
        ]
    f = evaluate(c, s, phi, r, a, gm)
    # Near a turning order; independent polynomial vs length-2190 recurrence.
    actual = [q.magnitude for q in (f.potential, f.outward, f.north, f.radial_second)]
    assert_allclose(actual, expected, rtol=3e-10, atol=0)


def test_cancellation_and_zero_with_large_power():
    a = 2.0**400
    c = np.array([1.0, 0, 0, np.ldexp(2 / np.sqrt(5), -800), 0, 0])
    s = np.zeros(6)
    f = evaluate(c, s, 0, 1, a, 1)
    # At the equator P20=-sqrt(5)/2, so V0+V2 cancels
    # to the rounding error of the supplied floating coefficient.
    assert abs(f.potential.magnitude) < 2e-15
    assert_allclose(f.outward.magnitude, 2.0, rtol=3e-15)
    assert_allclose(f.radial_second.magnitude, -10.0, rtol=3e-15)
    assert evaluate(np.zeros_like(c), s, 0, 1, a, 1).potential.magnitude == 0
    with pytest.raises(ValueError, match="positive radii"):
        evaluate(c, s, 0, 0, a, 1)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("selected", [False, True])
def test_opposing_coefficient_and_dimensional_scales(side, selected):
    # For C11 at the equator, a * GM = r = 1. The intermediate
    # C11 * a/r alone would overflow or underflow, depending on side.
    c = np.array([0, 0, 2.0 ** (600 * side)])
    a = 2.0 ** (550 * side)
    f = evaluate(c, np.zeros(3), 0, 1, a, 1 / a, selected)
    expected = np.sqrt(3) * c[-1]
    assert_allclose(f.potential.magnitude, expected, rtol=3e-15, atol=0)
    assert_allclose(f.outward.magnitude, -2 * expected, rtol=3e-15, atol=0)


def test_amplified_sectorial_with_moderate_radial_weight():
    # For cos(phi) about 2**-7.3 the degree 150 diagonal falls below
    # binary64 before applying GM/r. Use a second, very distant site to
    # ensure the first result does not depend on the evaluation block.
    n = 150
    phi = np.arccos(2.0**-7.3)
    c, s = np.zeros((2, harmonic_size(n)))
    c[-1] = 1
    with localcontext() as ctx:
        ctx.prec = 90
        factor = (
            Decimal(2 * (2 * n + 1)) * Decimal(factorial(2 * n))
        ).sqrt() / Decimal(2**n * factorial(n))
        expected = float(
            Decimal(2) ** 150 * factor * Decimal.from_float(float(np.cos(phi))) ** n
        )
    for block in (1, 2):
        f = harmonic_field(
            Harmonics(c, s),
            phi * u.rad,
            0 * u.rad,
            [1, 2.0**180] * u.m,
            gm=2.0**150 * u.m**3 / u.s**2,
            reference_radius=1 * u.m,
            block_size=block,
            quantities=("potential",),
        )
        assert_allclose(f.potential.magnitude, [expected, 0], rtol=3e-13, atol=0)


def test_phase_cancellation_before_physical_weights():
    # C11*cos(lon) and S11*sin(lon) cancel exactly for the represented
    # sine and cosine. Multiplying each by P11 first can leave a
    # rounding residual amplified by the radial factor of 2**625.
    lon = 0.789
    model = Harmonics([1, 0, np.sin(lon)], [0, 0, -np.cos(lon)])
    result = harmonic_field(
        model,
        0 * u.rad,
        lon * u.rad,
        1 * u.m,
        gm=1 * u.m**3 / u.s**2,
        reference_radius=2.0**625 * u.m,
        quantities=("potential", "vector", "radial_second"),
    )
    assert result.potential.magnitude == 1.0
    assert result.outward.magnitude == -1.0
    assert result.radial_second.magnitude == 2.0


@pytest.mark.parametrize("quantities", [None, ("potential", "vector", "radial_second")])
def test_no_centrifugal_field_on_rotation_axis(quantities):
    result = harmonic_field(
        Harmonics([0], [0]),
        90 * u.deg,
        0 * u.rad,
        1 * u.m,
        gm=1 * u.m**3 / u.s**2,
        reference_radius=1 * u.m,
        omega=1e160 * u.rad / u.s,
        quantities=quantities,
    )
    for value in result:
        assert value.magnitude == 0
