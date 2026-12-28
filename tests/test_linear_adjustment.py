"""Controls in the numerical units of the observations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.analysis import RankError, adjust_linear


def test_correlated_mean():
    # Unit-gain weights (w, 1-w) give variance 4w² - 2w + 2.
    # Allow 32 double precision rounding units in these small solves.
    tol = 32 * np.finfo(float).eps
    fit = adjust_linear([[1], [1]], [1, 5], [[4, 1], [1, 2]])

    assert fit.rank == fit.degrees_of_freedom == 1
    assert_allclose(fit.parameters, [4], rtol=tol)
    assert_allclose(fit.gain, [[0.25, 0.75]], rtol=tol)
    assert_allclose(fit.covariance, [[7 / 4]], rtol=tol)
    assert_allclose(fit.residuals, [-3, 1], rtol=tol)
    assert_allclose(fit.weighted_residuals, [-1, 1], rtol=tol)
    assert fit.chi_square == pytest.approx(4, rel=tol)


def test_permuted_mixed_units_and_signed_gain():
    # Constant datum error of standard deviation 2 adds only to the
    # intercept variance. Symmetry decouples the slope from the mean.
    a = np.array([[1, -1], [1, 0], [1, 1]])
    c = np.eye(3) + 4
    y = np.array([4, 3, 8])
    p = [2, 0, 1]
    units = np.array([1e-6, 1e3, 1])
    design = a[p] * units[:, None]
    cov = c[np.ix_(p, p)] * np.outer(units, units)
    fit = adjust_linear(design, y[p] * units, cov)

    # Compare in original units. Bound rounding in the scaled 3-row system.
    assert_allclose(fit.parameters, [5, 2], atol=2e-14, rtol=0)
    assert_allclose(fit.covariance, np.diag([13 / 3, 0.5]), atol=2e-14, rtol=0)
    assert_allclose(fit.gain * units, [[1 / 3] * 3, [0.5, -0.5, 0]], atol=2e-14, rtol=0)
    assert_allclose(fit.residuals / units, [1, 1, -2], atol=2e-14, rtol=0)


def test_diagonal_and_parameter_scale():
    a = [[1, 0], [1, 1e-12], [1, 1e-12]]
    y = [5, 6, 11]
    fit = adjust_linear(a, y, [1, 1, 4])
    assert_allclose(fit.parameters, [5, 2e12], rtol=2e-14)
    assert_allclose(fit.covariance, [[1, -1e12], [-1e12, 1.8e24]], rtol=2e-14)
    assert_allclose(fit.weighted_residuals, [0, -1, 1], atol=2e-14, rtol=0)
    assert fit.chi_square == pytest.approx(5, rel=2e-14)


def test_rank_diagnostics():
    for design in ([[1, 1]], [[1, 0], [1, 0]], [[1, 1], [2, 2]]):
        with pytest.raises(RankError) as exc:
            adjust_linear(design, np.ones(len(design)), np.ones(len(design)))
        assert exc.value.rank == 1 and exc.value.columns == 2

    # Whitening can magnify a differenced column containing only roundoff.
    with pytest.raises(RankError):
        adjust_linear([[1e-16], [0]], [1, 2], [1e-34, 1], column_scales=[1])


@pytest.mark.parametrize(
    "cov",
    [
        [1, 0],
        [1, -1],
        [1],
        [[1, 1], [1, 1]],
        [[1, 2], [2, 1]],
        [[1e-18, 1e-7], [0, 1e18]],
        [np.inf, 1],
    ],
)
def test_invalid_covariance(cov):
    with pytest.raises(ValueError, match="covariance"):
        adjust_linear([[1], [1]], [1, 2], cov)


@pytest.mark.parametrize(
    "bad",
    [
        [1, np.nan],
        [1, 2j],
        [True, False],
        [1, 2] * u.mm,
        [1],
        np.ma.array([1, 2], mask=[True, False]),
        [[1], [2]],
    ],
)
def test_invalid_observations(bad):
    with pytest.raises((TypeError, ValueError)):
        adjust_linear([[1], [1]], bad, [1, 1])


@pytest.mark.parametrize(
    "options",
    [
        {"rcond": np.nan},
        {"rcond": 0},
        {"rcond": 1},
        {"column_scales": [0]},
        {"column_scales": [1, 2]},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        adjust_linear([[1], [1]], [1, 2], [1, 1], **options)


@pytest.mark.parametrize("row", [np.ma.array([1], mask=True), np.array([1.0]) * u.m])
def test_nested_rows_keep_metadata_until_validation(row):
    with pytest.raises((ValueError, TypeError)):
        adjust_linear([row, [1]], [1, 4], [1, 1])


def test_finite_magnitudes_and_overflow():
    fit = adjust_linear([[1e155], [1e155]], [1e155, 1e155], [1, 1])
    assert_allclose(fit.parameters, [1], rtol=1e-14)
    assert_allclose(fit.covariance, [[5e-311]], rtol=2e-13, atol=0)

    with pytest.raises(FloatingPointError):
        adjust_linear([[1], [1]], [1e308, -1e308], [1, 1])


def test_ordinary_line_and_variance_factor():
    # Symmetric abscissae give orthogonal columns. The residual [1, -2, 1]
    # leaves the slope and intercept unchanged with one degree of freedom.
    design = [[1, -1], [1, 0], [1, 1]]
    fit = adjust_linear(design, [3, 2, 7])
    scaled = adjust_linear(design, [3, 2, 7], [4, 4, 4])

    assert_allclose(fit.parameters, [4, 2], atol=2e-14, rtol=0)
    assert fit.variance_factor == pytest.approx(6)
    assert scaled.variance_factor == pytest.approx(1.5)
    assert_allclose(fit.covariance, np.diag([1 / 3, 1 / 2]), atol=2e-14, rtol=0)
    for item in fit, scaled:
        assert_allclose(item.estimated_covariance, np.diag([2, 3]), atol=2e-14, rtol=0)

    with pytest.raises(ValueError, match="redundancy"):
        _ = adjust_linear([[1]], [2]).estimated_covariance

    with pytest.raises(FloatingPointError):
        _ = adjust_linear([[1e-154], [1e-154]], [-1e3, 1e3]).estimated_covariance
