"""Independent algebraic and geometric controls for implicit adjustment."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis import ConvergenceError, RankError, adjust_implicit


def level(x, y):
    return x[0] - y, np.ones((2, 1)), -np.eye(2)


def line(x, y):
    heights, differences = np.split(y, 2)
    eye = np.eye(len(heights))
    return x[0] * heights - differences, heights[:, None], np.hstack([x[0] * eye, -eye])


def test_joint_correlated_mean():
    fit = adjust_implicit(level, [0], [1, 5], [[4, 1], [1, 2]])

    # Both adjusted observations coincide with the correlated mean.
    # The unit-gain variance 4w² - 2w + 2 has minimum 7/4 at w = 1/4.
    # Allow for two decompositions and the iterative update.
    tol = 100 * np.finfo(float).eps
    assert_allclose(fit.parameters, [4], atol=tol, rtol=0)
    assert_allclose(fit.adjusted_observations, [4, 4], atol=tol, rtol=0)
    assert_allclose(fit.residuals, [-3, 1], atol=tol, rtol=0)
    assert_allclose(fit.gain, [[0.25, 0.75]], atol=tol, rtol=0)
    assert_allclose(fit.observation_gain, [[0.25, 0.75]] * 2, atol=tol, rtol=0)
    assert_allclose(fit.joint_covariance, np.full((3, 3), 7 / 4), atol=tol, rtol=0)
    assert fit.chi_square == pytest.approx(4, abs=tol)
    assert fit.degrees_of_freedom == 1


def test_fixed_heights_and_shared_ruler_scale():
    # For exact heights, through-origin slope is hᵀg/hᵀh.
    # A common fractional scale error ds adds -slope * ds to the slope.
    h = np.array([1.0, 2.0, 3.0])
    g = -300 * h
    c = np.diag([0.0] * 3 + [1.0] * 3)
    fixed = adjust_implicit(line, [-200], np.r_[h, g], c)
    assert_allclose(fixed.gain[0, 3:], h / 14, atol=1e-14, rtol=0)
    assert_allclose(fixed.covariance, [[1 / 14]], rtol=2e-14)

    scale = np.r_[h * 0.0005, np.zeros(3)]
    shared = adjust_implicit(line, [-200], np.r_[h, g], c + np.outer(scale, scale))
    # Allow accumulated roundoff at a slope of 300.
    assert_allclose(shared.gain @ scale, [0.15], atol=2e-13, rtol=0)
    assert_allclose(shared.covariance, [[1 / 14 + 0.15**2]], atol=2e-13, rtol=0)
    assert_allclose(
        shared.joint_covariance[0, 1:4], 0.15 * scale[:3], atol=2e-15, rtol=0
    )


def test_orthogonal_line_with_nonzero_misfit():
    # The closest line through the origin is the first principal axis
    # of the measured points. The discarded eigenvalue is the cost.
    points = np.array([[1.0, 2.1], [2.0, 3.8], [4.0, 8.2]])
    eig, axes = np.linalg.eigh(points.T @ points)
    axis = axes[:, -1]
    projected = np.outer(points @ axis, axis)
    fit = adjust_implicit(
        line, [1.2], points.T.ravel(), np.ones(6), atol=1e-12, rtol=1e-13
    )

    assert fit.iterations > 2 and fit.degrees_of_freedom == 2
    assert_allclose(fit.parameters, [axis[1] / axis[0]], atol=2e-12, rtol=0)
    assert_allclose(fit.adjusted_observations, projected.T.ravel(), atol=2e-12, rtol=0)
    assert_allclose(fit.chi_square, eig[0], atol=2e-12, rtol=0)
    assert_allclose(fit.closure, 0, atol=3e-12)
    assert_allclose(fit.residuals.reshape(2, 3).T @ axis, 0, atol=3e-12)
    # Independently differentiate the constraint at the tangent point.
    # The tangent covariance must annihilate the condition normals.
    _, a, b = line(fit.parameters, fit.adjusted_observations)
    assert_allclose(np.column_stack((a, b)) @ fit.joint_covariance, 0, atol=1e-13)


def test_signed_gains_at_an_exact_fit():
    y = np.array([1.0, 2.0, 3.0, 6.0])

    def fit(values):
        return adjust_implicit(
            line, [3], values, [1.0, 2.0, 1.0, 3.0], atol=1e-13, rtol=0
        )

    result = fit(y)
    for index in range(4):
        # Central derivative truncation O(step²) and binary64 rounding
        # O(eps/step) are both below 1e-8 for these unit-scale inputs.
        step = 1e-5 * np.eye(4)[index]
        plus, minus = fit(y + step), fit(y - step)
        for key, gain in [
            ("parameters", result.gain),
            ("adjusted_observations", result.observation_gain),
        ]:
            derivative = (getattr(plus, key) - getattr(minus, key)) / 2e-5
            assert_allclose(derivative, gain[:, index], atol=1e-8, rtol=0)


def test_nonconvergence_and_rank():
    with pytest.raises(ConvergenceError) as exc:
        adjust_implicit(line, [0], [1, 2, 3, 5], [1] * 4, max_iterations=1)
    assert exc.value.iterations == 1
    with pytest.raises(RankError):
        adjust_implicit(line, [0], [0, 0, 3, 5], [1] * 4)
    with pytest.raises(ValueError, match="covariance"):
        adjust_implicit(level, [0], [1, 5], [0, 0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": 0},
        {"max_iterations": True},
        {"rtol": np.nan},
        {"atol": 0},
    ],
)
def test_settings(kwargs):
    with pytest.raises(ValueError):
        adjust_implicit(level, [0], [2, 4], [1, 1], **kwargs)


def test_invalid_model_and_weights():
    with pytest.raises(ValueError, match="Jacobian"):
        adjust_implicit(level, [1, 2], [1, 5], [1, 1])
    with pytest.raises(ValueError, match="covariance"):
        adjust_implicit(level, [0], [1, 5], [[1, 2], [2, 1]])


def test_common_source_cannot_weight_an_exact_difference():
    row = np.array([[1.0, -1.0, 0.0]])

    def difference(x, y):
        return x - row @ y, [[1]], -row

    with pytest.raises(ValueError, match="condition covariance"):
        adjust_implicit(difference, [-1], [0, 1, 2], np.ones((3, 3)))


def test_precision_need_not_be_representable():
    # The inverse variance exceeds float64 range, while the projection
    # still gives the arithmetic mean and a finite joint covariance.
    result = adjust_implicit(level, [0], [0, 0], [1e-309, 1e-309])
    assert_allclose(result.observation_gain, np.full((2, 2), 0.5), atol=2e-14, rtol=0)
    assert_allclose(
        result.joint_covariance, np.full((3, 3), 5e-310), rtol=2e-13, atol=0
    )
