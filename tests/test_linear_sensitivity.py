"""Signed design derivatives of least-squares estimates at fixed covariance."""

import pickle
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis import (
    LinearAdjustment,
    LinearSensitivity,
    adjust_huber,
    adjust_linear,
    cross_covariance,
    propagate_responses,
)


def test_correlated_refits_with_nonzero_residual():
    a = np.column_stack((np.ones(4), [-1, 0, 1, 2]))
    y = np.array([2, 1, 4, 3])
    c = np.diag([1, 4, 2, 3]) + 0.5
    lower = np.linalg.cholesky(c)

    def refit(design):
        white = np.linalg.solve(lower, design)
        return np.linalg.lstsq(white, np.linalg.solve(lower, y), rcond=None)[0]

    fit = adjust_linear(a, y, c)
    local = fit.sensitivity()
    assert isinstance(local, LinearSensitivity)
    np.testing.assert_array_equal(local.gain, fit.gain)
    np.testing.assert_array_equal(local.covariance, fit.covariance)

    # For this well-scaled fit the centred difference has order h²
    # truncation and a few dozen rounding errors amplified by 1/h.
    # Omitting the effect on the transpose changes one gain by 0.47.
    for j in range(2):
        gain = local.design_gain(j)
        assert gain.shape == (2, 4)
        for step in (1e-3, 1e-4, 1e-5):
            tol = step**2 + 48 * np.finfo(float).eps / step
            for i in range(4):
                delta = np.zeros_like(a)
                delta[i, j] = step
                change = (refit(a + delta) - refit(a - delta)) / (2 * step)
                assert_allclose(gain[:, i], change, rtol=0, atol=tol)


def test_shared_response_at_mixed_row_scales():
    # The straight line has intercept 4 and slope 2. Move the central
    # abscissa by t and its reading by 2t. Its residual stays -2 to
    # first order before refitting. Only the slope score changes, by -2t.
    # Dividing by the sum of squared abscissae gives a slope change of -t.
    order = [1, 2, 0]
    scale = np.array([1e-6, 1e3, 1])
    a = np.array([[1, -1], [1, 0], [1, 1]])[order] * scale[:, None]
    y = np.array([3, 2, 7])[order] * scale
    c = scale**2
    dx = np.array([[scale[0]], [0], [0]])
    target = {"source": [[3.0]]}

    for fit in (adjust_linear(a, y, c), adjust_huber(a, y, c, cutoff=10)):
        local = fit.sensitivity()
        changes = propagate_responses(
            2,
            (local.gain, {"source": 2 * dx}),
            (local.design_gain(np.int64(1)), {"source": dx}),
        )
        cov = cross_covariance(changes, target, shape=(2, 1))

        # Allow for whitening, basis changes and cancellation of two
        # paths of order one through the intercept.
        assert_allclose(cov, [[0], [-3]], atol=3e-14, rtol=0)


@pytest.mark.parametrize("option", ["allow_singular", "allow_rank_deficient"])
def test_eligible_dense_fit_and_discarded_stochastic_direction(option):
    a = [[1], [1]]
    fit = adjust_linear(a, [2, 4], **{option: True})
    # Direct differentiation of (2 a1 + 4 a2) / (a1² + a2²) at (1, 1).
    assert_allclose(fit.sensitivity().design_gain(0), [[-2, -1]], rtol=3e-15)

    # Positive definite, yet the solver discards the low-variance difference.
    c = [[1, 0.999999], [0.999999, 1]]
    truncated = adjust_linear(a, [1, 1], c, rcond=0.01, **{option: True})
    assert truncated.degrees_of_freedom == 0
    with pytest.raises(ValueError, match="residual directions"):
        truncated.sensitivity()


def test_exact_equations_and_unidentified_parameters():
    fixed = adjust_linear(np.eye(2), [1, 2], constraints=([[1, 0]], [1]))
    exact = adjust_linear(np.eye(2), [1, 2], [1, 0], allow_singular=True)
    free = adjust_linear([[-1, 1]], [2], allow_rank_deficient=True)
    for fit in fixed, exact, free:
        with pytest.raises(ValueError, match="Design sensitivity"):
            fit.sensitivity()


def test_square_fit_owns_its_derivatives_and_checks_columns():
    fit = adjust_linear([[2]], [6])
    local = fit.sensitivity()
    for values in fit.parameters, fit.covariance, fit.gain, fit.weighted_residuals:
        values[:] = 0
    # x = 6/a has derivative -6/a² at a = 2 with no residual degrees of freedom.
    assert_allclose(local.design_gain(0), [[-1.5]], rtol=1e-15)
    np.testing.assert_array_equal(local.covariance, [[0.25]])
    for column in (False, np.bool_(True), -1, 1, 0.5):
        with pytest.raises(ValueError, match="column"):
            local.design_gain(column)


def test_unrepresentable_gains():
    # The fit and its variance are finite, but -2/a² overflows.
    with pytest.raises(FloatingPointError):
        adjust_linear([[1e-154]], [2]).sensitivity().design_gain(0)

    local = adjust_linear([[1]], [2]).sensitivity()
    local.gain[0, 0] = np.nan
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        local.design_gain(0)


@pytest.mark.parametrize("scale", [1e160, 1e162])
def test_variance_underflow_can_destroy_a_representable_derivative(scale):
    # For equal design entries s, the first derivative is -1e150/s².
    # Its two terms need a variance of 1/(2s²), subnormal or rounded to zero.
    fit = adjust_linear([[scale], [scale]], [0, 2e150])
    with pytest.raises(FloatingPointError, match="Rescale"):
        fit.sensitivity()


@pytest.mark.parametrize("scale", [1e-80, 1e-10])
@pytest.mark.parametrize("allow_singular", [True, False])
def test_weighted_residual_underflow(scale, allow_singular):
    # Multiplication by the formal variance 5e307 would restore a
    # first-order term of ±scale/2 if the score had retained precision.
    fit = adjust_linear(
        [[1], [1]], [scale, 3 * scale], [1e308] * 2, allow_singular=allow_singular
    )
    with pytest.raises(FloatingPointError, match="weighted residual"):
        fit.sensitivity()


def test_exact_dense_solution_can_have_rounded_residuals():
    # Projection may give an exact zero score while y - Ax is nonzero
    # at round-off. The derivative reduces to minus the observation gain.
    fit = adjust_linear([[2], [1]], [2, 1], allow_rank_deficient=True)
    assert_allclose(fit.sensitivity().design_gain(0), [[-0.4, -0.2]], rtol=3e-15)


def test_saved_adjustments_need_evidence_of_full_rank_and_no_constraints():
    fit = adjust_linear([[1], [1]], [2, 4])
    saved = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(
        saved.sensitivity().design_gain(0), fit.sensitivity().design_gain(0)
    )

    # The earlier nine-field state cannot certify whether the covariance
    # was singular, even if the solution was unique and has redundancy.
    state = fit.__getstate__()[:9]
    restored = LinearAdjustment.__new__(LinearAdjustment)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    for item in restored, replace(restored), pickle.loads(pickle.dumps(restored)):
        np.testing.assert_array_equal(item.parameters, fit.parameters)
        np.testing.assert_array_equal(item.gain, fit.gain)
        with pytest.raises(ValueError, match="Design sensitivity"):
            item.sensitivity()

    for malformed in (state[:-1], [*state, None], [*state, True, False]):
        with pytest.raises(ValueError, match="state"):
            LinearAdjustment.__new__(LinearAdjustment).__setstate__(malformed)
