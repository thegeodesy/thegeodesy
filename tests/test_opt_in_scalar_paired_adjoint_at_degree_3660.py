"""Independent real-basis columns and high-degree scalar inner products."""

from decimal import Decimal, localcontext
from math import cos, factorial, pi, sin, sqrt

import numpy as np
import pytest
from scipy.special import eval_legendre

from thegeodesy import u
from thegeodesy.gravity import harmonic_field
from thegeodesy.numerics import (
    AngularField,
    Harmonics,
    associated_legendre,
    grid_adjoint,
    grid_synthesis,
    harmonic_index,
    harmonic_size,
    synthesis,
    synthesis_adjoint,
)


def polynomial_columns(phi, lam):
    # Closed-form 4pi normalised, phase-free P_nm through degree two.
    x, c = np.sin(phi), np.cos(phi)
    p = np.stack(
        [
            np.ones_like(x),
            sqrt(3) * x,
            sqrt(3) * c,
            sqrt(5) * (3 * x * x - 1) / 2,
            sqrt(15) * x * c,
            sqrt(15) * c * c / 2,
        ],
        axis=-1,
    )
    order = np.array([0, 0, 1, 0, 1, 2])
    return p * np.cos(lam[..., None] * order), p * np.sin(lam[..., None] * order)


@pytest.mark.parametrize("block_size", [1, 3])
def test_polynomial_and_repeated_sites(block_size):
    phi = np.array([[0.31, -0.7, 0.31], [pi / 2, -pi / 2, 0.0]])
    lam = np.array([[0.23, -0.9, 0.23], [0.4, 1.3, -0.6]])
    y = np.array([[0.7, -0.4, -0.2], [-0.3, 0.1, -0.2]])
    a, b = polynomial_columns(phi, lam)
    expected = (a.reshape(6, 6).T @ y.ravel(), b.reshape(6, 6).T @ y.ravel())
    actual = synthesis_adjoint(
        y, 2, phi, lam, extended_degree=True, block_size=block_size
    )
    previous = synthesis_adjoint(y, 2, phi, lam, block_size=block_size)
    # 128 eps covers short trigonometric products and row reduction.
    for v, old, target in zip(
        (actual.cosine, actual.sine),
        (previous.cosine, previous.sine),
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(v, target, rtol=0, atol=128 * np.finfo(float).eps)
        np.testing.assert_allclose(v, old, rtol=0, atol=128 * np.finfo(float).eps)
    np.testing.assert_array_equal(actual.sine[[0, 1, 3]], 0)


def sectorial(degree, phi, multiplier=1):
    if abs(phi) == pi / 2:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 75
        normal = Decimal(2 * (2 * degree + 1) * factorial(2 * degree)).sqrt() / Decimal(
            factorial(degree)
        )
        return float(normal * (Decimal(cos(phi)) / 2) ** degree * Decimal(multiplier))


@pytest.mark.parametrize("degree", [2251, 3660])
def test_high_degree_columns_and_inner_product(degree):
    phi = np.array([0.31, 0.0, 0.31, pi / 2, -pi / 2])
    lam = np.array([0.23, -0.9, 0.23, 0.4, 1.3])
    y = np.array([0.7, -0.4, -0.2, -0.3, 0.1])
    dual = synthesis_adjoint(y, degree, phi, lam, extended_degree=True, block_size=3)
    zonals = np.arange(degree + 1) * (np.arange(degree + 1) + 1) // 2
    np.testing.assert_array_equal(dual.sine[zonals], 0)
    # Low-degree polynomial columns are independent of the high band.
    a, b = polynomial_columns(phi, lam)
    np.testing.assert_allclose(dual.cosine[:6], a.T @ y, rtol=0, atol=3e-14)
    np.testing.assert_allclose(dual.sine[:6], b.T @ y, rtol=0, atol=3e-14)
    # Independent ordinary Legendre polynomials (SciPy) and sectorial
    # closed form (Decimal factorial, 75-digit arithmetic).
    zonal = sqrt(2 * degree + 1) * eval_legendre(degree, np.sin(phi))
    p = np.array([sectorial(degree, p) for p in phi])
    expected_c = y @ (p * np.cos(degree * lam))
    expected_s = y @ (p * np.sin(degree * lam))
    # Allow high-order trig and recurrence errors (absolute on O(1..100)).
    assert dual.cosine[zonals[-1]] == pytest.approx(y @ zonal, rel=0, abs=3e-10)
    assert dual.cosine[-1] == pytest.approx(expected_c, rel=0, abs=3e-10)
    assert dual.sine[-1] == pytest.approx(expected_s, rel=0, abs=3e-10)
    c, s = np.zeros((2, harmonic_size(degree)))
    c[[0, 1, 2, zonals[-1], -1]] = [0.3, -0.1, 0.05, 1e-3, -2e-3]
    s[[2, 5, -1]] = [0.2, 0.03, 3e-3]
    field = Harmonics(c, s)
    del c, s
    actual = synthesis(field, phi, lam, extended_degree=True, block_size=2)
    left = y @ actual
    right = dual.cosine @ field.cosine + dual.sine @ field.sine
    # A few sparse coefficients with finite values; different block sizes
    # deliberately change accumulation order.
    assert left == pytest.approx(right, rel=0, abs=5e-11)
    for operation in (
        lambda: synthesis_adjoint(y, degree, phi, lam),
        lambda: associated_legendre(degree, 0.0),
        lambda: grid_adjoint([[1.0]], degree, [0.0], [0.0], sample_count=1),
        lambda: grid_synthesis(field, [0.0], [0.0], sample_count=1),
        lambda: harmonic_field(
            field,
            0 * u.rad,
            0 * u.rad,
            2 * u.m,
            gm=1 * u.m**3 / u.s**2,
            reference_radius=1 * u.m,
        ),
    ):
        with pytest.raises(ValueError, match="2190"):
            operation()


@pytest.mark.parametrize("longitude", [0.0, pi / (2 * 3660)])
def test_tiny_basis_times_large_signed_samples(longitude):
    degree = 3660
    phi = 0.65
    # P_nn rounds to zero alone, but times 1e280 it is representable.
    assert sectorial(degree, phi) == 0.0
    y = np.array([1e280, -2e279])
    target = sectorial(degree, phi, float(y[0] + y[1]))
    assert target > 0
    dual = synthesis_adjoint(
        y, degree, [phi, phi], longitude, extended_degree=True, block_size=1
    )
    # Allow the accumulated diagonal recurrence roundoff and the small
    # longitude phase's own binary64 rounding; no absolute zero loophole.
    assert dual.cosine[-1] == pytest.approx(
        target * cos(degree * longitude), rel=3e-12, abs=0
    )
    assert dual.sine[-1] == pytest.approx(
        target * sin(degree * longitude), rel=3e-12, abs=0
    )
    assert dual.sine[harmonic_index(degree, 0)] == 0


def test_guards_before_allocation(monkeypatch):
    from thegeodesy.numerics import _transforms

    def fail(*args, **kwargs):
        raise AssertionError("allocation or site conversion before validation")

    monkeypatch.setattr(_transforms, "_sites", fail)
    monkeypatch.setattr(_transforms.np, "zeros", fail)
    with pytest.raises(ValueError, match="3660"):
        synthesis_adjoint(object(), 3661, object(), object(), extended_degree=True)
    with pytest.raises(ValueError, match="2190"):
        synthesis_adjoint(object(), 2191, object(), object())
    with pytest.raises(ValueError, match="unweighted scalar"):
        synthesis_adjoint(
            object(),
            3660,
            object(),
            object(),
            degree_weights=object(),
            extended_degree=True,
        )
    with pytest.raises(ValueError, match="unweighted scalar"):
        synthesis_adjoint(
            AngularField(None, None, None),
            3660,
            object(),
            object(),
            extended_degree=True,
        )
    with pytest.raises(TypeError, match="extended_degree"):
        synthesis_adjoint(object(), 3660, object(), object(), extended_degree=1)


def test_invalid_scalar_samples():
    with pytest.raises(ValueError, match="shape"):
        synthesis_adjoint([1, 2], 1, 0, 0, extended_degree=True)
    with pytest.raises(ValueError, match="finite"):
        synthesis_adjoint(float("inf"), 1, 0, 0, extended_degree=True)
    with pytest.raises(TypeError):
        synthesis_adjoint(np.ma.masked, 1, 0, 0, extended_degree=True)
    with pytest.raises(FloatingPointError):
        synthesis_adjoint(1.1e308, 1, pi / 2, 0, extended_degree=True)


def test_opt_in_pair_preserves_a_small_basis_below_the_default_limit():
    degree = 128
    latitude = 1.569
    weight = 1e280
    expected = sectorial(degree, latitude, weight)
    assert sectorial(degree, latitude) == 0.0 < expected

    c = np.zeros(harmonic_size(degree))
    c[-1] = weight
    field = Harmonics(c, np.zeros_like(c))
    value = synthesis(field, latitude, 0.0, extended_degree=True)
    response = synthesis_adjoint(
        weight, degree, latitude, 0.0, extended_degree=True
    ).cosine[-1]

    # Allow diagonal recurrence rounding without masking complete underflow.
    assert response == pytest.approx(expected, rel=2e-13, abs=0)
    assert value == pytest.approx(expected, rel=2e-13, abs=0)
