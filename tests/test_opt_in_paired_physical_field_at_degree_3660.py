"""Independent differentiated polynomial columns and opt-in physical guards."""

from decimal import Decimal, localcontext
from math import cos, factorial, pi, sin, sqrt

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.gravity import (
    HarmonicField,
    SelectedHarmonicField,
    harmonic_field,
    harmonic_tensor,
    radial_factors,
)
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size

ACC = u.m / u.s**2
POT = u.m**2 / u.s**2
GM = u.m**3 / u.s**2
UNITS = (POT, ACC, ACC, ACC, u.s**-2)
ALL = ("potential", "vector", "radial_second")


def packed(n, terms):
    c, s = np.zeros((2, harmonic_size(n)))
    for degree, order, cosine, sine in terms:
        i = harmonic_index(degree, order)
        c[i], s[i] = cosine, sine
    return Harmonics(c, s)


def column(n, m, c, s, phi, lam, r, a, gm):
    """Independent finite polynomial for sectorial and n-m=2 tesseral."""
    with localcontext() as ctx:
        ctx.prec = 100
        t, x = Decimal(sin(phi)), Decimal(cos(phi))
        norm = (
            Decimal(2 * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()
        base = norm * Decimal(factorial(2 * m)) / Decimal(2**m * factorial(m)) * x**m
        lam_g = Decimal(m) + Decimal(".5")
        if n == m:
            p, derivative = Decimal(1), Decimal(0)
        else:
            assert n - m == 2
            p = 2 * lam_g * (lam_g + 1) * t * t - lam_g
            derivative = 4 * lam_g * (lam_g + 1) * t
        # Differentiate the polynomial independently, not the Legendre rows.
        latitude = base * (x * derivative - m * t / x * p)
        legendre = base * p
        co, si = Decimal(cos(m * lam)), Decimal(sin(m * lam))
        phase = Decimal(c) * co + Decimal(s) * si
        transverse = Decimal(s) * co - Decimal(c) * si
        radius = Decimal(r)
        weight = Decimal(gm) / radius * (Decimal(a) / radius) ** n
        v = weight * legendre * phase
        return np.array(
            [
                float(v),
                float(-(n + 1) * v / radius),
                float(weight * latitude * phase / radius),
                float(weight * m * legendre / x * transverse / radius),
                float((n + 1) * (n + 2) * v / radius**2),
            ]
        )


def evaluate(model, phi, lam, r, a, gm, **kw):
    return harmonic_field(
        model,
        phi * u.rad,
        lam * u.rad,
        r * u.m,
        gm=gm * GM,
        reference_radius=a * u.m,
        extended_degree=True,
        **kw,
    )


@pytest.mark.parametrize("degree", [2251, 3660])
def test_independent_tesseral_sectorial_and_radial_amplification(degree):
    # At 3660, (a/r)^n overflows and cos(phi)^n underflows separately.
    # Their weighted products are ordinary finite physical values.
    terms = [(degree, degree, 0.25, -0.4), (degree, degree - 2, -1e-4, 3e-4)]
    model = packed(degree, terms)
    if degree == 3660:
        phi = np.array([np.arccos(0.4), -np.arccos(0.4), np.arccos(0.4)])
        a, r = 2.5, np.array([1.0, 1.0001, 1.0002])
    else:
        phi = np.array([0.036, -0.052, 0.036])
        a, r = 2.0, np.array([2.0, 2.0001, 2.0002])
    lam = np.array([0.234, -0.321, 0.234])
    gm = 4.0
    result = evaluate(model, phi, lam, r, a, gm, quantities=ALL, block_size=2)
    actual = np.array([q.m_as(unit) for q, unit in zip(result, UNITS, strict=True)])
    contributions = np.array(
        [
            [column(*term, p, longitude, radius, a, gm) for term in terms]
            for p, longitude, radius in zip(phi, lam, r, strict=True)
        ]
    )
    expected = contributions.sum(axis=1).T
    # Roundoff in 3660 factors/recurrence steps and differentiated phase
    # may accumulate. Compare to contribution scale, not a cancelled sum.
    scale = np.abs(contributions).sum(axis=1).T
    assert np.isfinite(actual).all() and np.all(scale > 0)
    assert np.max(np.abs(actual - expected) / scale) < 2e-11
    assert np.all(actual != 0)
    assert isinstance(result, SelectedHarmonicField)
    assert tuple(q.units for q in result) == UNITS


def test_order_one_polar_meridians():
    n, m = 3660, 1
    c, s = 0.2, -0.3
    model = packed(n, [(n, m, c, s)])
    phi = np.array([pi / 2, pi / 2, -pi / 2, -pi / 2])
    lam = np.array([0.0, pi / 2, 0.8, -0.9])
    r = np.array([2.0, 2.0001, 2.0002, 2.0])
    f = evaluate(model, phi, lam, r, 2.0, 4.0, quantities=ALL, block_size=4)
    # P'_n(±1)=(±1)^(n-1)*n(n+1)/2. Thus P_n1/cos(phi)
    # tends to ±sqrt((2n+1)n(n+1)/2) for this even n.
    limit = sqrt((2 * n + 1) * n * (n + 1) / 2) * np.sign(phi) ** (n - 1)
    weight = 4 / r**2 * (2 / r) ** n * limit
    north = -np.sign(phi) * weight * (c * np.cos(lam) + s * np.sin(lam))
    east = weight * (s * np.cos(lam) - c * np.sin(lam))
    np.testing.assert_array_equal(f.potential.magnitude, 0)
    np.testing.assert_array_equal(f.outward.magnitude, 0)
    np.testing.assert_array_equal(f.radial_second.magnitude, 0)
    # Repeated pole positions at different meridians give the correct
    # signed horizontal limits. No dividing by a zero cosine.
    np.testing.assert_allclose(f.north.magnitude, north, rtol=2e-11, atol=0)
    np.testing.assert_allclose(f.east.magnitude, east, rtol=2e-11, atol=0)


def test_high_degree_monopole_and_return_types():
    model = packed(3660, [(0, 0, 1.0, 0.0)])
    r = np.array([2.0, 3.0, 1.0])
    f = evaluate(model, 0.4, 0.8, r, 2.0, 4.0, block_size=3)
    assert isinstance(f, HarmonicField)
    np.testing.assert_allclose(f.potential.magnitude, 4 / r, rtol=1e-15, atol=0)
    np.testing.assert_allclose(f.outward.magnitude, -4 / r**2, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(f.north.magnitude, 0)
    np.testing.assert_array_equal(f.east.magnitude, 0)
    selected = evaluate(model, 0.4, 0.8, r, 2.0, 4.0, quantities=("radial_second",))
    assert selected[:4] == (None,) * 4
    np.testing.assert_allclose(
        selected.radial_second.magnitude, 8 / r**3, rtol=1e-15, atol=0
    )
    # Other interfaces and ordinary call retain the lower degree limit.
    kw = dict(gm=4 * GM, reference_radius=2 * u.m)
    for operation in (
        lambda: harmonic_field(model, 0 * u.rad, 0 * u.rad, 2 * u.m, **kw),
        lambda: harmonic_tensor(model, 0 * u.rad, 0 * u.rad, 2 * u.m, **kw),
        lambda: radial_factors(3660, 2 * u.m, reference_radius=2 * u.m),
    ):
        with pytest.raises(ValueError, match="2190"):
            operation()


def test_guards_before_site_or_output_allocation(monkeypatch):
    from thegeodesy.gravity import _harmonics

    too_high = packed(3661, [])
    small = Harmonics([1], [0])
    kw = dict(gm=4 * GM, reference_radius=2 * u.m)

    def fail(*args, **kwargs):
        raise AssertionError("site decoding or physical allocation before validation")

    monkeypatch.setattr(_harmonics, "_coordinates", fail)
    monkeypatch.setattr(_harmonics, "_selected", fail)
    monkeypatch.setattr(_harmonics, "_physical_sums", fail)
    for field, options, match in (
        (too_high, {"extended_degree": True}, "3660"),
        (too_high, {}, "2190"),
        (small, {"extended_degree": True, "omega": 0 * u.rad / u.s}, "rotation"),
        (small, {"extended_degree": True, "quantities": ("tensor",)}, "distinct"),
        (small, {"extended_degree": True, "quantities": ()}, "distinct"),
        (
            small,
            {"extended_degree": True, "quantities": ("vector", "vector")},
            "distinct",
        ),
        (small, {"extended_degree": True, "block_size": 0}, "positive"),
    ):
        with pytest.raises(ValueError, match=match):
            harmonic_field(field, object(), object(), object(), **kw, **options)
    with pytest.raises(TypeError, match="extended_degree"):
        harmonic_field(small, object(), object(), object(), **kw, extended_degree=1)


def test_opt_in_low_degree_selection_and_invalid_sites():
    model = Harmonics([1, 0, 0.3], [0, 0, -0.2])
    r = np.array([[2.0, 3.0], [2.5, 4.0]])
    phi = np.array([[0.0, 0.2], [0.4, -0.7]])
    lam = np.array([[0.2, 0.3], [0.5, -0.8]])
    f = evaluate(model, phi, lam, r, 2.0, 4.0, quantities=ALL, block_size=1)
    regular = harmonic_field(
        model,
        phi * u.rad,
        lam * u.rad,
        r * u.m,
        gm=4 * GM,
        reference_radius=2 * u.m,
        quantities=ALL,
        block_size=4,
    )
    for a, b in zip(f, regular, strict=True):
        np.testing.assert_allclose(a.magnitude, b.magnitude, atol=3e-14, rtol=0)
    for name, enabled in (("potential", (1, 0, 0, 0, 0)), ("vector", (0, 1, 1, 1, 0))):
        selected = evaluate(model, phi, lam, r, 2.0, 4.0, quantities=(name,))
        assert tuple(x is not None for x in selected) == tuple(map(bool, enabled))
    with pytest.raises(ValueError, match="positive radii"):
        evaluate(model, 0.0, 0.0, 0.0, 2.0, 4.0)
    with pytest.raises(ValueError, match="equal shapes"):
        evaluate(model, np.ones(3), np.ones(2), 2.0, 2.0, 4.0)
    with pytest.raises(FloatingPointError):
        evaluate(Harmonics([1, 0, 1], [0, 0, 0]), 0.0, 0.0, 1.0, 1e308, 1e308)


def _gegenbauer(k, m, t):
    """Explicit coefficients of (1-2tz+z²)^(-m-1/2), not a degree recurrence."""
    lam = Decimal(m) + Decimal("0.5")
    rising = Decimal(1)
    for i in range(k):
        rising *= lam + i
    term = rising * (2 * t) ** k / Decimal(factorial(k))
    total = term
    for i in range(k // 2):
        term *= -Decimal((k - 2 * i) * (k - 2 * i - 1)) / (
            (i + 1) * (lam + k - i - 1) * (2 * t) ** 2
        )
        total += term
    return total


def _tesseral_reference(n, m, phi, lam, radius, a, gm, c, s, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        t, x = Decimal(sin(phi)), Decimal(cos(phi))
        normal = (
            Decimal(2 * (2 * n + 1))
            * Decimal(factorial(n - m))
            / Decimal(factorial(n + m))
        ).sqrt()
        factor = normal * Decimal(factorial(2 * m)) / Decimal(2**m * factorial(m))
        poly = _gegenbauer(n - m, m, t)
        derivative = Decimal(2 * m + 1) * _gegenbauer(n - m - 1, m + 1, t)
        p = factor * x**m * poly
        d = factor * (-m * t * x ** (m - 1) * poly + x ** (m + 1) * derivative)
        r = Decimal(radius)
        weight = Decimal(gm) / r * (Decimal(a) / r) ** n
        co, si = Decimal(cos(m * lam)), Decimal(sin(m * lam))
        aligned = Decimal(c) * co + Decimal(s) * si
        v = weight * p * aligned
        return (
            v,
            -(n + 1) * v / r,
            weight * d * aligned / r,
            weight * m * p / x * (Decimal(s) * co - Decimal(c) * si) / r,
            (n + 1) * (n + 2) * v / r**2,
        )


def test_tesseral_turning_order_polynomial():
    n, m = 3660, 1346
    phi, lam = float(np.arccos(1 / np.e)), 0.014
    a, radius, gm = 6378137.0, 6377637.0, 3.986004418e14
    c, s = 2e-6, -3e-6
    model = packed(n, [(n, m, c, s)])
    args = (n, m, phi, lam, radius, a, gm, c, s)
    low = _tesseral_reference(*args, 1800)
    high = _tesseral_reference(*args, 2200)
    with localcontext() as ctx:
        ctx.prec = 100
        # Check convergence of the independently cancelled polynomial
        # before interpreting any difference from the binary64 recurrence.
        assert all(
            abs(x / y - 1) < Decimal("1e-90") for x, y in zip(low, high, strict=True)
        )
    f = evaluate(model, phi, lam, radius, a, gm, quantities=ALL)
    actual = np.array([q.m_as(unit) for q, unit in zip(f, UNITS, strict=True)])
    # Near the turning order a 3660-step recurrence/differentiation is
    # less well conditioned than the near-sectorial controls.
    np.testing.assert_allclose(
        actual, np.array([float(x) for x in high]), rtol=5e-10, atol=0
    )
