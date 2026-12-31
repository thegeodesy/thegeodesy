"""Rank of unit waves on an hourly grid with a common zero phase."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis.constituents import fit_constituents

# Absolute threshold covers roundoff in phases up to 62 radians.
TOL = 1e-12
PHASE = 2 * np.pi * np.arange(48)[:, None] * [1, 5] / 24
WAVES = np.exp(1j * PHASE)
SINE = np.sin(PHASE[:, 0])


def test_alias_and_sign():
    full = fit_constituents(SINE, WAVES, atol=TOL)
    assert full.rank == 4
    assert_allclose(full.coefficients, [-1j, 0], atol=TOL, rtol=0)

    # On six-hour samples the waves differ by whole cycles.
    z = WAVES[::6]
    fit = fit_constituents(SINE[::6], z, atol=TOL, block_size=1)
    assert fit.rank == 2
    assert_allclose(fit.coefficients, [-0.5j, -0.5j], atol=TOL, rtol=0)
    assert_allclose(np.column_stack((z.real, -z.imag)) @ fit.null_space, 0, atol=TOL)
    assert_allclose(
        np.linalg.norm(fit.null_space, axis=1), np.sqrt(0.5), atol=TOL, rtol=0
    )


def test_duplicate_nuisance():
    fit = fit_constituents(SINE, WAVES, nuisance=np.ones((48, 2)), atol=TOL)
    assert fit.rank == 5
    assert_allclose(fit.null_space[2:], 0, atol=TOL)
    assert_allclose(fit.coefficients, [-1j, 0], atol=TOL, rtol=0)


def test_one_active_row():
    fit = fit_constituents([2, 9], [[1], [1j]], weights=[4, 0])
    assert fit.rank == 1
    assert fit.null_space.shape == (2, 1)
    assert_allclose(fit.coefficients, [2])
    assert_allclose(fit.covariance, np.diag([0.25, 0]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": [0, 0]},
        {"weights": [-1, 1]},
        {"weights": [1, np.nan]},
        {"weights": [np.inf, 1]},
        {"weights": [1]},
        {"weights": [[1], [1]]},
        {"block_size": 0},
        {"atol": -1},
        {"rtol": np.inf},
        {"nuisance": [[1]]},
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        fit_constituents([1, 2], [[1], [1j]], **kwargs)


def test_masked_wave_row():
    with pytest.raises(ValueError, match="unmasked"):
        fit_constituents([9, 2], [np.ma.array([1j], mask=True), [1]])


@pytest.mark.skipif(
    np.finfo(np.longdouble).tiny >= np.finfo(float).tiny,
    reason="Requires extended exponent range",
)
@pytest.mark.parametrize("weight", ["-1e-400", "1e-400"])
def test_weight_underflow(weight):
    weights = np.array([1, weight], dtype=np.longdouble)
    assert weights[1] != 0
    message = "non-negative" if weights[1] < 0 else "floating-point range"
    with pytest.raises(ValueError, match=message):
        fit_constituents([1, 2], [[1], [1]], weights=weights)


def test_qr_range():
    try:
        fit = fit_constituents([1, 1], [[1e308], [1e308]])
    except ValueError as error:
        assert "floating-point range" in str(error)
    else:
        assert fit.rank == 1


def test_mixed_wave_units():
    from thegeodesy import u

    with pytest.raises(TypeError, match="without units"):
        fit_constituents([1, 2], [np.array([1]) * u.m, np.array([1]) * u.s])


@pytest.mark.parametrize("attribute", ["unit", "units"])
def test_nested_unit_attribute(attribute):
    class Magnitude(float):
        pass

    value = Magnitude(1)
    setattr(value, attribute, "m")
    for rows in ([[1], [value]], np.array([[1], [value]], dtype=object)):
        with pytest.raises(TypeError, match="without units"):
            fit_constituents([1, 2], rows)


@pytest.mark.parametrize("name", ["atol", "rtol"])
def test_cutoff_sign(name):
    zero = np.longdouble(0)
    fit = fit_constituents([1, 2], [[1], [1]], **{name: zero})
    assert fit.rank == 1
    for invalid in (np.nan, np.inf, -np.inf, -np.finfo(np.longdouble).tiny):
        with pytest.raises(ValueError, match="non-negative cutoff"):
            fit_constituents([1, 2], [[1], [1]], **{name: invalid})


@pytest.mark.parametrize("size", [1, 3, 8192])
def test_binary_scaling(size):
    # Equal columns split the response equally in the minimum-norm solution.
    # Allow several ulps for QR and SVD in these dimensionless controls.
    for exponent in (-500, 500):
        a = np.ldexp(1.0, exponent)
        fit = fit_constituents([a] * 4, [[complex(a, -a)]] * 4, block_size=size, atol=a)
        assert fit.rank == 1
        assert_allclose(fit.coefficients, [0.5 + 0.5j], rtol=4e-15, atol=0)
        assert_allclose(
            fit.covariance, np.ldexp(1 / 16, -2 * exponent), rtol=4e-15, atol=0
        )


@pytest.mark.parametrize(
    ("y", "z"),
    [
        (1.4e308, complex(1.4e308, -1.4e308)),
        (1e-200, 1e-200),
        (1e308, 1e-100),
        (1e-308, 1e100),
    ],
)
def test_unrepresentable_covariance_or_coefficient(y, z):
    with pytest.raises(ValueError, match="floating-point range"):
        fit_constituents([y], [[z]])


def test_weighted_small_imaginary_column():
    # Whitening restores a unit design. The imaginary parameter has opposite sign.
    a = np.ldexp(1.0, -500)
    fit = fit_constituents([a], [[1j * a]], weights=[np.ldexp(1.0, 1000)])
    assert fit.rank == 1
    assert fit.coefficients[0] == -1j
    assert_allclose(fit.covariance, np.diag([0, 1]), rtol=0, atol=0)


def test_large_response_with_finite_solution():
    fit = fit_constituents([1.4e308], [[1 - 1j]])
    assert fit.rank == 1
    assert_allclose(fit.coefficients, [7e307 + 7e307j], rtol=4e-15, atol=0)


@pytest.mark.skipif(
    np.finfo(np.longdouble).tiny >= np.finfo(float).tiny,
    reason="Requires extended exponent range",
)
@pytest.mark.parametrize("mass", [6, 7, 8])
@pytest.mark.parametrize(("size", "scale"), [(1, 2.0), (8192, 1.0)])
def test_subnormal_weight_precision(mass, size, scale):
    # Dimensionless rows contribute 1 and mass to the unscaled information.
    # Allow several ulps for QR and SVD, including a separate zero-weight block.
    weights = np.array(["1", f"{mass}e-324", "0"], dtype=np.longdouble)
    fit = fit_constituents(
        [0, 1e162, 9],
        [[scale], [scale * 1e162], [1j]],
        weights=weights,
        block_size=size,
    )
    assert fit.rank == fit.degrees_of_freedom == 1
    assert_allclose(fit.coefficients, [mass / (1 + mass) / scale], rtol=4e-15, atol=0)
    variance = 1 / (1 + mass) / scale**2
    assert_allclose(fit.covariance, np.diag([variance, 0]), rtol=4e-15, atol=0)


@pytest.mark.parametrize("exponent", [-1074, 1022])
def test_extreme_binary_weights(exponent):
    # Both whitened rows have unit magnitude, even at the smallest subnormal.
    a = np.ldexp(1.0, -exponent // 2)
    fit = fit_constituents(
        [0, a], [[1], [a]], weights=[1, np.ldexp(1.0, exponent)], block_size=1
    )
    assert fit.rank == fit.degrees_of_freedom == 1
    assert_allclose(fit.coefficients, [0.5], rtol=4e-15, atol=0)
    assert_allclose(fit.covariance, np.diag([0.5, 0]), rtol=4e-15, atol=0)
