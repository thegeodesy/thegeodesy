"""Physical corrections, curvature and invariants in robust condition equations."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis import ConvergenceError, adjust_implicit_huber


def level(x, values):
    n = len(values)
    return x[0] - values, np.ones((n, 1)), -np.eye(n)


def test_level_with_shared_source():
    f = np.array([[1], [-1], [0], [2]])
    y = np.array([6.4, 10.6, 4.3, 1.1])
    fit = adjust_implicit_huber(
        level,
        [0],
        y,
        np.eye(4) + f @ f.T,
        shared=f,
        groups=list("aabc"),
        cutoff=1,
        rtol=1e-12,
        atol=1e-12,
    )
    # Independent errors [3,4,-.7,-.7] give scores [.6,.8,-.7,-.7].
    # Sum zero and signed source projection -1.6 fix the solution.
    # Allow for several final update tolerances.
    assert_allclose(fit.parameters, [5], rtol=0, atol=1e-11)
    assert_allclose(fit.adjusted_observations, [5] * 4, rtol=0, atol=1e-11)
    assert_allclose(fit.source_offsets, [-1.6], rtol=0, atol=1e-11)
    assert_allclose(fit.radii, [5, 0.7, 0.7], rtol=0, atol=1e-11)
    # Differentiate these two score equations with the radial score
    # derivative [[16,-12],[-12,9]]/125 for the first group.
    assert_allclose(
        fit.gain, [[-12 / 275, 9 / 275, 674 / 825, 32 / 165]], rtol=0, atol=1e-11
    )
    assert_allclose(
        fit.joint_covariance, np.full((5, 5), 7306 / 9075), rtol=0, atol=1e-11
    )


def slope(x, measured):
    y, h = measured.reshape(2, -1)
    b = np.column_stack((-np.eye(len(y)), x[0] * np.eye(len(y))))
    return h * x[0] - y, h[:, None], b


def curvature(x, measured, multipliers):
    h = np.zeros((len(measured) + 1,) * 2)
    h[0, -len(multipliers) :] = multipliers
    h[-len(multipliers) :, 0] = multipliers
    return h


@pytest.mark.parametrize("second", [None, curvature])
def test_moving_line_with_a_clipped_pair(second):
    u = np.array([3, -0.5, -0.5])
    measured = np.r_[6 + u / np.sqrt(5), 3 - 2 * u / np.sqrt(5)]
    options = dict(
        groups=list("abcabc"), cutoff=1, curvature=second, rtol=1e-12, atol=1e-12
    )

    def solve(y):
        return adjust_implicit_huber(slope, [1.8], y, np.ones(6), **options)

    fit = solve(measured)
    # The orthogonal signed distances (y-ah)/sqrt(1+a²) are u at a=2.
    # Scores [1,-.5,-.5] sum to zero and all projections are (6,3).
    assert_allclose(fit.parameters, [2], atol=2e-11, rtol=0)
    assert_allclose(fit.adjusted_observations, [6] * 3 + [3] * 3, atol=2e-11, rtol=0)
    assert_allclose(fit.weights, [1 / 3, 1, 1], atol=2e-11, rtol=0)
    assert_allclose(fit.objective, 2.75, atol=2e-11, rtol=0)
    # Differentiating the profiled loss gives curvature 173/50.
    # A fixed tangent would miss rotation and give zero for this entry.
    assert_allclose(fit.gain[0, 0], 4 * np.sqrt(5) / 173, atol=2e-10, rtol=0)

    def output(y):
        result = solve(y)
        return np.r_[result.parameters, result.adjusted_observations]

    # Centred differences balance truncation against the solve error/h.
    changes = 1e-4 * np.eye(6)
    derivative = np.column_stack(
        [(output(measured + d) - output(measured - d)) / 2e-4 for d in changes]
    )
    assert_allclose(
        np.vstack((fit.gain, fit.observation_gain)), derivative, atol=3e-8, rtol=0
    )
    assert_allclose(fit.joint_covariance, derivative @ derivative.T, atol=6e-8, rtol=0)


def test_exact_arguments_and_singular_group():
    # First three independent unit errors balance one clipped error.
    # All heights are the same exact two-metre baseline.
    measured = [4, 4, 4, 10, 2, 2, 2, 2]
    fit = adjust_implicit_huber(slope, [2], measured, [1] * 4 + [0] * 4, cutoff=1)
    assert_allclose(fit.parameters, [13 / 6], rtol=0, atol=1e-10)
    assert_allclose(fit.covariance, [[1 / 12]], rtol=0, atol=1e-10)
    assert_allclose(fit.residuals[4:], 0, atol=0)
    assert_allclose(fit.radii[4:], 0, atol=0)

    def sum_condition(x, obs):
        return x - obs.sum(), [[1]], [[-1, -1]]

    singular = adjust_implicit_huber(
        sum_condition, [0], [1, 1], np.ones((2, 2)), groups=[0, 0]
    )
    assert_allclose(singular.parameters, [2], rtol=1e-14)
    assert_allclose(singular.covariance, [[4]], rtol=1e-14)


def test_invalid_and_nonsmooth_models():
    with pytest.raises(ValueError, match="cutoff"):
        adjust_implicit_huber(level, [0], [-1, 0, 1], [1] * 3, cutoff=1)
    with pytest.raises(ValueError, match="positive curvature"):
        adjust_implicit_huber(level, [1.5], [0, 0, 3, 3], [1] * 4, cutoff=1)
    with pytest.raises(ValueError, match="condition covariance"):
        adjust_implicit_huber(level, [0], [1, 1], [1, 0])
    with pytest.raises(ConvergenceError):
        adjust_implicit_huber(level, [0], [0, 1, 7], [1] * 3, max_iterations=1)
    with pytest.raises(ValueError, match="Hessian"):
        adjust_implicit_huber(
            level, [0], [0, 1], [1, 1], curvature=lambda *args: np.eye(2)
        )
    with pytest.raises(ValueError, match="Cross-group"):
        adjust_implicit_huber(level, [0], [0, 1], [[1, 0.1], [0.1, 1]])


def test_exact_argument_inside_correlated_group():
    def fixed(x, measured):
        return x - measured[1], [[1]], [[0, -1, 0]]

    covariance = [[2.06, 0, 0.1], [0, 0, 0], [0.1, 0, 2.07]]
    with pytest.raises(ValueError, match="condition covariance"):
        adjust_implicit_huber(fixed, [2], [3, 2, 1], covariance, groups=["g"] * 3)
