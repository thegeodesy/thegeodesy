"""Independent monomial integrals and endpoint limits in a Legendre basis."""

from fractions import Fraction
from math import comb

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.numerics import legendre_moments, legendre_product_integrals

METHODS = ("recurrence", "gauss", "adaptive")

# Explicit polynomials in increasing powers, independent of basis evaluation.
POLYNOMIALS = (
    (1,),
    (0, 1),
    (Fraction(-1, 2), 0, Fraction(3, 2)),
    (0, Fraction(-3, 2), 0, Fraction(5, 2)),
    (Fraction(3, 8), 0, Fraction(-30, 8), 0, Fraction(35, 8)),
    (0, Fraction(15, 8), 0, Fraction(-70, 8), 0, Fraction(63, 8)),
)


def _integral(p, q, bounds):
    a, b = map(Fraction, bounds)
    result = Fraction(0)
    for i, c in enumerate(p):
        for j, d in enumerate(q):
            power = i + j + 1
            result += c * d * (b**power - a**power) / power
    return float(result)


@pytest.mark.parametrize("power", [0, 1, 2, 7])
def test_monomial_moments(power):
    bounds = (-0.75, 0.5)
    monomial = [0] * power + [1]
    expected = [_integral(p, monomial, bounds) for p in POLYNOMIALS]

    result = legendre_moments(5, lambda x: x**power, interval=bounds)

    assert result.shape == (6,)
    # Allow about 10 binary64 round-offs at unit scale, including true zeros.
    np.testing.assert_allclose(result, expected, atol=2.5e-15, rtol=0)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n,k", [(0, 0), (0, 3), (5, 3), (4, 5)])
def test_rectangular_products(method, n, k):
    bounds = (-0.75, 0.5)
    expected = [
        [_integral(p, q, bounds) for q in POLYNOMIALS[: k + 1]]
        for p in POLYNOMIALS[: n + 1]
    ]

    result = legendre_product_integrals(n, k, interval=bounds, method=method)

    assert result.shape == (n + 1, k + 1)
    np.testing.assert_allclose(result, expected, atol=2.5e-15, rtol=0)


@pytest.mark.parametrize("method", METHODS)
def test_full_interval_orthogonality(method):
    # DLMF Table 18.3.1, weight one. The 13-node rule incurs rounding in
    # both the weights and basis, so allow 50 eps on a unit scale.
    expected = np.eye(16, 10) * (2 / (2 * np.arange(10) + 1))

    result = legendre_product_integrals(15, 9, method=method)

    np.testing.assert_allclose(result, expected, atol=1.2e-14, rtol=0)


def test_high_odd_degrees_on_half_interval():
    # Integrating Rodrigues' formula once gives the central binomial
    # coefficient from the derivative at zero for odd degree 2j+1.
    result = legendre_product_integrals(0, 981, interval=(0, 1))
    for j in (0, 17, 179, 490):
        expected = (-1) ** j * comb(2 * j, j) / (4**j * (2 * j + 2))
        # Allow accumulated rounding over roughly 1000 recurrence steps.
        np.testing.assert_allclose(result[0, 2 * j + 1], expected, atol=0, rtol=3e-13)


@pytest.mark.parametrize("coordinate,sign", [("1-x", 1), ("1+x", -1)])
@pytest.mark.parametrize("method", METHODS)
def test_tiny_endpoint_distances(coordinate, sign, method):
    # The polynomial argument rounds to the endpoint. The interval area
    # and the integrand t must still vary with the supplied distance.
    width = 5e-17
    expected = np.array([1, sign, 1, sign])

    products = legendre_product_integrals(
        3, 1, interval=(0, width), coordinate=coordinate, method=method
    )
    moments = legendre_moments(
        3, lambda t: t, interval=(0, width), coordinate=coordinate
    )

    # The omitted terms are below 4 eps relative at these degrees.
    np.testing.assert_allclose(
        products, width * np.outer(expected, [1, sign]), atol=0, rtol=3e-15
    )
    np.testing.assert_allclose(moments, expected * width**2 / 2, atol=0, rtol=3e-15)


def test_high_degree_endpoint_change_below_coordinate_resolution():
    n = 359
    width = 5e-17
    # Integrating P_n(1-t) through the linear term leaves a relative
    # remainder below (n(n+1) width)^2 / 48, less than 1e-24.
    expected = width * (1 - n * (n + 1) * width / 4)

    result = legendre_product_integrals(n, 0, interval=(0, width), coordinate="1+x")

    np.testing.assert_allclose(result[n, 0], -expected, atol=0, rtol=4e-15)


@pytest.mark.parametrize("coordinate,sign", [("1-x", 1), ("1+x", -1)])
def test_recurrence_resolves_tiny_missing_area(coordinate, sign):
    width = 5e-17
    result = legendre_product_integrals(3, interval=(width, 2), coordinate=coordinate)

    # The full integral of P1 vanishes. Its integral on the omitted part
    # is sign * width * (1 - width/2), with width/2 below one round-off.
    np.testing.assert_allclose(result[0, 1], -sign * width, atol=0, rtol=3e-15)


@pytest.mark.parametrize("width", [9.99e-5, 1e-4, 1.001e-4])
def test_short_interval_transition(width):
    # P2(1-t) = 1 - 3t + 3t²/2. Check both sides of the method switch
    # with a tolerance scaled by interval length, including the diagonal.
    expected = width * (
        1 - 3 * width + 4 * width**2 - 2.25 * width**3 + 0.45 * width**4
    )
    result = legendre_product_integrals(2, interval=(0, width), coordinate="1-x")

    np.testing.assert_allclose(result[2, 2], expected, atol=0, rtol=5e-15)


def test_angular_distance_from_antipode():
    # For x = -cos(t), the positive measure is sin(t) dt. Reconstructing
    # sin(pi-t) here would lose precision. O(t^4) is negligible.
    delta = np.pi - (np.pi - 1e-14)
    result = legendre_moments(
        3, np.sin, interval=(0, delta), coordinate=lambda t: -np.cos(t)
    )

    expected = delta**2 / 2 * np.array([1, -1, 1, -1])
    np.testing.assert_allclose(result, expected, atol=0, rtol=3e-15)


def test_supplied_breakpoints_in_integration_variable():
    # A narrow pulse would be missed by ordinary interior nodes.
    a, b = 0.25, 0.25 + 2**-20

    result = legendre_moments(
        1,
        lambda t: float(a < t < b),
        interval=(0, 2),
        coordinate="1-x",
        points=[a, b],
        epsabs=0,
        epsrel=1e-10,
    )

    expected = [b - a, (b - a) * (1 - (a + b) / 2)]
    np.testing.assert_allclose(result, expected, atol=0, rtol=2e-15)


@pytest.mark.parametrize("method", METHODS)
def test_empty_interval(method):
    result = legendre_product_integrals(2, 3, interval=(1, 1), method=method)
    np.testing.assert_array_equal(result, np.zeros((3, 4)))

    moments = legendre_moments(2, lambda t: 1 / t, interval=(0, 0))
    np.testing.assert_array_equal(moments, np.zeros(3))


def test_adaptive_nonconvergence():
    with pytest.raises(ArithmeticError):
        legendre_moments(24, np.exp, limit=1)
    with pytest.raises(ArithmeticError):
        legendre_product_integrals(24, 3, method="adaptive", limit=1)


@pytest.mark.parametrize("degree", [-1, 2.5, True, np.bool_(False)])
def test_invalid_degrees(degree):
    with pytest.raises((TypeError, ValueError)):
        legendre_moments(degree, np.sin)
    with pytest.raises((TypeError, ValueError)):
        legendre_product_integrals(3, degree)


@pytest.mark.parametrize(
    "options",
    [
        {"interval": [0]},
        {"interval": (1, -1)},
        {"interval": (-1.1, 0)},
        {"interval": (0, 2.1), "coordinate": "1-x"},
        {"interval": (0, np.nan)},
        {"interval": [0, 1] * u.m},
        {"coordinate": "other"},
        {"epsabs": -1},
        {"epsabs": 0, "epsrel": 0},
        {"epsrel": np.inf},
        {"points": [0, np.nan]},
        {"points": [[1]]},
        {"limit": False},
        {"limit": 0},
        {"weight": "cos"},
    ],
)
def test_invalid_arguments(options):
    with pytest.raises((TypeError, ValueError)):
        legendre_moments(1, np.sin, **options)
    with pytest.raises((TypeError, ValueError)):
        legendre_product_integrals(1, method="adaptive", **options)


def test_product_method_contract():
    with pytest.raises(ValueError, match="method"):
        legendre_product_integrals(2, method="unknown")
    with pytest.raises(ValueError, match="adaptive"):
        legendre_product_integrals(2, epsabs=1e-8)
    with pytest.raises(TypeError, match="linear"):
        legendre_product_integrals(2, coordinate=np.cos)


@pytest.mark.parametrize(
    "integrand",
    [0, lambda t: [t], lambda t: np.nan, lambda t: 1j, lambda t: t * u.m],
)
def test_invalid_integrand(integrand):
    with pytest.raises((TypeError, ValueError)):
        legendre_moments(1, integrand)


def test_argument_outside_legendre_domain():
    with pytest.raises(ValueError, match="arguments"):
        legendre_moments(1, np.exp, coordinate=lambda t: 1.5)
