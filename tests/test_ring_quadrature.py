"""Independent Newtonian integrals for synthetic sheets."""

import decimal
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.gravity.near_field import ring_attraction

# Synthetic SI scales give the dimensionless kernel numerically.
G = 1 * u.m**3 / u.kg / u.s**2
LOAD = u.kg / u.m**2


def rings(edges, density=1, radius=10, height=1):
    return ring_attraction(
        edges * u.m,
        density * LOAD,
        radius=radius * u.m,
        height=height * u.m,
        gravitational_constant=G,
    ).m_as(u.m / u.s**2)


@pytest.mark.parametrize("height", [0.1, 100.0])
@pytest.mark.parametrize("inner", [0, 1])
def test_flat_limit(inner, height):
    # Rationalised difference of disk attractions, retaining far-field digits.
    a, b = np.hypot(height, inner), np.hypot(height, 3)
    expected = 2 * np.pi * height * (9 - inner**2) / (a * b * (a + b))
    values = [
        rings(np.linspace(inner, 3, 65), radius=r, height=height)
        for r in (1e6, 1e9, 1e12)
    ]
    errors = np.abs(np.array(values) / expected - 1)
    # First curvature term scales as R²/(2rh), below 5e-11 here.
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 6e-11


def test_complete_shell_and_partition():
    # Shell theorem and round-off in range differences.
    total = 4 * np.pi * (10 / 11) ** 2
    edges = np.linspace(0, 10 * np.pi, 101)
    assert rings(edges) == pytest.approx(total, rel=5e-15, abs=0)
    assert rings(edges[:31]) + rings(edges[30:]) == pytest.approx(
        total, rel=5e-15, abs=0
    )
    assert rings([0, 2, 3], [0, -1]) == pytest.approx(-rings([2, 3]), rel=5e-15, abs=0)


@pytest.mark.parametrize("height", [0.2, 100])
def test_varying_load(height):
    # Independent polar integration with a linear mass profile.
    def kernel(t):
        vertical = height + 10 * (1 - np.cos(t))
        horizontal = 10 * np.sin(t)
        return (
            2
            * np.pi
            * 100
            * np.sin(t)
            * (1 + t)
            * vertical
            / np.hypot(vertical, horizontal) ** 3
        )

    reference = quad(kernel, 0, 1, epsabs=1e-13, epsrel=1e-12)[0]
    errors = []
    for count in (64, 128, 256, 512, 1024, 2048):
        edges = np.linspace(0, 10, count + 1)
        mean = 1 + (edges[:-1] + edges[1:]) / 20
        errors.append(abs(rings(edges, mean, height=height) / reference - 1))
    # Midpoint error is second order once width is small compared with height.
    assert np.all(np.diff(errors) < 0)
    for coarse, fine in pairwise(errors[1:]):
        assert 3.9 < coarse / fine < 4.1
    assert errors[4] < 1e-6
    assert errors[-1] < 3e-8


@pytest.mark.parametrize("edges", [[0], [-1, 1], [1, 1], [2, 1], [0, 32], [0, np.nan]])
def test_invalid_edges(edges):
    with pytest.raises(ValueError):
        rings(edges)


def test_invalid_scales_and_load():
    with pytest.raises(ValueError):
        rings([0, 1], height=0)
    with pytest.raises(ValueError):
        rings([0, 1], radius=-1)
    with pytest.raises(ValueError):
        rings([0, 1], [1, 2])
    with pytest.raises((TypeError, ValueError)):
        rings([0, 1], u.m)


def test_final_product_overflow():
    with pytest.raises(FloatingPointError):
        ring_attraction(
            [0, 10] * u.m,
            1 * LOAD,
            radius=10 * u.m,
            height=1 * u.m,
            gravitational_constant=1e308 * G,
        )


def test_shell_sum_overflow():
    edges = np.linspace(0, 10 * np.pi, 101)
    with pytest.raises(FloatingPointError):
        rings(edges, 2e307)
    # A smaller G makes the same shell representable.
    result = ring_attraction(
        edges * u.m,
        2e307 * LOAD,
        radius=10 * u.m,
        height=1 * u.m,
        gravitational_constant=0.5 * G,
    )
    assert result.m_as(u.m / u.s**2) == pytest.approx(
        4 * np.pi * (10 / 11) ** 2 * 1e307, rel=5e-15
    )
    # Partial sums exceed float64 before the negative outer load.
    loads = np.full(100, 3e307)
    loads[40:] *= -1
    expected = (rings(edges[:41]) - rings(edges[40:])) * 3e307
    assert rings(edges, loads) == pytest.approx(expected, rel=5e-15)


@pytest.mark.parametrize(
    "radius,height,lower,upper,expected",
    [
        (1, 1, 3.1415926535897927, np.pi, 1.0680916283236488e-31),
        (10, 0.1, 31.41592653589792, 10 * np.pi, 1.086317863864301e-30),
        (7, 100, 16.999999999999996, 17, 8.08529647564735e-18),
        (1, 1, 9.999999999999997e-16, 1e-15, 2.4782796245465246e-45),
        (1, 1e-15, 9.999999999999999e-16, 1e-15, 4.381020820483246e-16),
        (1, 1, 0, 1e-15, 3.141592653589794e-30),
    ],
)
def test_narrow_bounds(radius, height, lower, upper, expected):
    # Direct 90-digit quadrature of the polar Newton kernel (mpmath 1.3.0).
    # Convert binary64 arc lengths exactly before dividing by radius.
    for sign in (-1, 1):
        result = rings([lower, upper], sign, radius, height)
        assert result == pytest.approx(sign * expected, rel=1e-9, abs=0)


@pytest.mark.parametrize("radius", [1e-300, 1e-200, 1e-160, 1, 1e160, 1e300])
def test_shell_scale(radius):
    # Shell theorem at twice the sheet radius, including a split at the equator.
    end = np.pi * radius
    for edges in ([0, end], [0, end / 2, end]):
        assert rings(edges, radius=radius, height=radius) == pytest.approx(
            np.pi, rel=5e-15, abs=0
        )
    # Integrate the polar kernel over one representable step at t = 1.
    upper = np.nextafter(radius, np.inf)
    kernel = 2 * np.pi * np.sin(1) * (2 - np.cos(1)) / (5 - 4 * np.cos(1)) ** 1.5
    expected = kernel * ((upper - radius) / radius)
    assert rings([radius, upper], radius=radius, height=radius) == pytest.approx(
        expected, rel=5e-15, abs=0
    )


def test_small_observer_separation():
    # At one height from the axis the cap tends to a planar disk.
    expected = 2 * np.pi * (1 - 1 / np.sqrt(2))
    assert rings([0, 1], radius=1e200) == pytest.approx(expected, rel=5e-15, abs=0)


def test_scaled_remote_shell():
    # The weight is about 4 pi times 10^-400, while G times density overflows.
    result = ring_attraction(
        [0, np.pi] * u.m,
        1e200 * LOAD,
        radius=1 * u.m,
        height=1e200 * u.m,
        gravitational_constant=1e200 * G,
    )
    assert result.m_as(u.m / u.s**2) == pytest.approx(4 * np.pi, rel=5e-15, abs=0)
    with pytest.raises(FloatingPointError):
        rings([0, np.pi], radius=1, height=1e200)


@pytest.mark.parametrize("rounding", [decimal.ROUND_UP, decimal.ROUND_FLOOR])
def test_decimal_context_isolation(rounding):
    def values():
        return (
            rings([1, 3], radius=1e12),
            rings([np.nextafter(np.pi, 0), np.pi], radius=1),
        )

    expected = values()
    assert expected[1] == pytest.approx(1.0680916283236488e-31, rel=1e-9, abs=0)
    with decimal.localcontext() as caller:
        caller.prec = 3
        caller.rounding = rounding
        caller.Emin, caller.Emax = -2, 2
        caller.traps[decimal.Inexact] = caller.traps[decimal.Rounded] = True
        caller.clear_flags()
        caller.flags[decimal.DivisionByZero] = True
        before = repr(caller)
        assert values() == expected
        assert decimal.getcontext() is caller
        assert repr(caller) == before
