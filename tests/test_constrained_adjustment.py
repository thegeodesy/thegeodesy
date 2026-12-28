"""Small networks with independent datum, redundancy and covariance checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis import RankError, adjust_linear

# Unit-scale integer systems of order at most 4. Allow about 100 rounding
# units for orthogonal decompositions, projections and back-substitution.
TOL = 2.5e-14


def test_free_network_and_fixed_datum():
    a = [[-1, 1, 0], [0, -1, 1]]
    with pytest.raises(RankError) as exc:
        adjust_linear(a, [2, 5], [1, 4])
    assert exc.value.rank == 2

    free = adjust_linear(a, [2, 5], [1, 4], allow_rank_deficient=True)
    assert_allclose(free.parameters, [-3, -1, 4], rtol=0, atol=TOL)
    assert_allclose(abs(free.null_space), 1 / np.sqrt(3), atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="not estimable"):
        free.contrast([1, 0, 0])
    assert_allclose(free.contrast([-1, 0, 1]), [7, 5], atol=TOL, rtol=0)

    fixed = adjust_linear(a, [2, 5], [1, 4], constraints=([[1, 0, 0]], [10]))
    assert fixed.degrees_of_freedom == 0
    assert_allclose(fixed.parameters, [10, 12, 17], atol=TOL, rtol=0)
    assert_allclose(fixed.contrast([0, 0, 1]), [17, 5], atol=TOL, rtol=0)
    assert_allclose(fixed.gain, [[0, 0], [1, 0], [1, 1]], atol=TOL, rtol=0)


def test_redundant_differences():
    # Independent legs with the return tie computed from those same legs.
    a = np.array([[1, 0], [0, 1], [-1, -1]])
    c = a @ np.diag([1, 4]) @ a.T
    fit = adjust_linear(a, [2, 5, -7], c, allow_singular=True)
    assert fit.degrees_of_freedom == 0 and fit.rank == 2
    assert_allclose(fit.parameters, [2, 5], atol=TOL, rtol=0)
    assert_allclose(fit.covariance, np.diag([1, 4]), atol=TOL, rtol=0)
    assert_allclose(fit.gain @ a, np.eye(2), atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="exact"):
        adjust_linear(a, [2, 5, -7.001], c, allow_singular=True)


def test_singular_information_is_not_discarded():
    # A single additive error leaves the slope exactly determined.
    a = [[1, 0], [1, 1]]
    fit = adjust_linear(a, [3, 8], np.ones((2, 2)), allow_singular=True)
    assert_allclose(fit.parameters, [3, 5], atol=TOL, rtol=0)
    assert_allclose(fit.gain, [[1, 0], [-1, 1]], atol=TOL, rtol=0)
    assert_allclose(fit.covariance, [[1, 0], [0, 0]], atol=TOL, rtol=0)

    with pytest.raises(ValueError, match="exact"):
        adjust_linear(
            [[1], [1]], [981000000, 981000000.001], np.ones((2, 2)), allow_singular=True
        )


def test_exact_and_random_levels():
    fit = adjust_linear([[1], [1]], [4, 7], [0, 9], allow_singular=True)
    assert fit.degrees_of_freedom == 1
    assert fit.chi_square == pytest.approx(1, rel=TOL)
    assert_allclose(fit.gain, [[1, 0]], atol=TOL, rtol=0)
    assert_allclose(fit.covariance, [[0]], atol=TOL, rtol=0)

    exact = adjust_linear([[1], [1]], [4, 4], [0, 0], allow_singular=True)
    assert exact.degrees_of_freedom == 0 and exact.chi_square == 0
    assert_allclose(exact.parameters, [4], atol=TOL, rtol=0)


def test_nonzero_dependent_constraints_and_incompatible_datum():
    h = [[1, 1], [2, 2]]
    fit = adjust_linear(np.eye(2), [1, 5], [1, 4], constraints=(h, [11, 22]))
    # The sum must rise by 5. Split its correction in the variance ratio.
    assert_allclose(fit.parameters, [2, 9], atol=TOL, rtol=0)
    assert_allclose(fit.gain, [[0.8, -0.2], [-0.8, 0.2]], atol=TOL, rtol=0)
    assert_allclose(fit.covariance, [[0.8, -0.8], [-0.8, 0.8]], atol=TOL, rtol=0)
    assert fit.degrees_of_freedom == 1
    assert fit.chi_square == pytest.approx(5, rel=TOL)
    with pytest.raises(ValueError, match="constraint"):
        adjust_linear(np.eye(2), [1, 5], [1, 4], constraints=(h, [11, 23]))
    with pytest.raises(ValueError, match=r"exact|constraint"):
        adjust_linear([[1]], [2], [0], allow_singular=True, constraints=([[1]], [3]))


def test_correlated_constrained_normal_equations():
    # Check the reduced solution against Lagrange multipliers with
    # covariance, observations and parameter units all different.
    a = np.array([[2.0, 1], [4, -1], [1, 3]])
    c = np.array([[3.0, 1, 0], [1, 2, 0.1], [0, 0.1, 5]])
    h = np.array([[1.0, -2]])
    y = np.array([1.0, 3, 4])
    normal = a.T @ np.linalg.inv(c)
    bordered = np.block([[normal @ a, h.T], [h, np.zeros((1, 1))]])
    reference = np.linalg.solve(bordered, [*(normal @ y), 2.0])

    scale = np.array([1e-5, 1, 1e6])
    fit = adjust_linear(
        a * scale[:, None],
        y * scale,
        c * np.outer(scale, scale),
        constraints=(h, [2.0]),
    )
    assert_allclose(fit.parameters, reference[:2], atol=TOL, rtol=0)
    assert_allclose(fit.covariance, np.linalg.inv(bordered)[:2, :2], atol=TOL, rtol=0)
    assert_allclose(
        fit.gain @ (c * np.outer(scale, scale)) @ fit.gain.T,
        fit.covariance,
        atol=TOL,
        rtol=0,
    )


@pytest.mark.parametrize("c", [[[1, 1], [1, 0]], [[1, 2], [2, 1]], [-1, 0]])
def test_invalid_semidefinite(c):
    with pytest.raises(ValueError, match="semidefinite"):
        adjust_linear([[1], [1]], [1, 1], c, allow_singular=True)


def test_zero_datum_in_combined_equations():
    h = [[1, 0, 0], [1, 1, 0]]
    fit = adjust_linear(np.eye(3), [1, 2, 3], [1] * 3, constraints=(h, [0, 1]))
    assert_allclose(fit.parameters, [0, 1, 3], atol=TOL, rtol=0)

    fit = adjust_linear(
        [[1, 0], [1, 1], [0, 1]], [0, 1, 2], [0, 0, 1], allow_singular=True
    )
    assert_allclose(fit.parameters, [0, 1], atol=TOL, rtol=0)


def test_free_contrast_with_disparate_parameters():
    a = [[1, 1e-15]]
    fit = adjust_linear(a, [1], [1], allow_rank_deficient=True)
    assert_allclose(fit.contrast(a[0]), [1, 1], atol=TOL, rtol=0)

    fit = adjust_linear([[1, 0]], [1], [1], allow_rank_deficient=True)
    with pytest.raises(ValueError, match="estimable"):
        fit.contrast([1e15, 1])

    free = adjust_linear([[0, 0]], [0], [1], allow_rank_deficient=True)
    assert free.rank == 0 and free.degrees_of_freedom == 1


def test_contrast_independent_of_parameter_order():
    for row in ([1, 1e-15], [1e-15, 1]):
        fit = adjust_linear([row], [1], [1], allow_rank_deficient=True)
        assert_allclose(fit.contrast(row), [1, 1], atol=TOL, rtol=0)
    fit = adjust_linear(
        [[1, 1, 1], [0, 1, 1]], [2, 1], [1, 1], allow_rank_deficient=True
    )
    assert_allclose(fit.contrast([1, 0, 0]), [1, 2], atol=TOL, rtol=0)


def test_large_unrelated_level_cannot_mask_conflicting_constraints():
    with pytest.raises(ValueError, match="constraint"):
        adjust_linear(
            [[1, 0]], [981000000], [1], constraints=([[0, 1], [0, 1]], [0, 1e-5])
        )


@pytest.mark.parametrize("ratio", [1, 10, 100, 1000])
def test_complete_cycle_with_unequal_level_variances(ratio):
    # Form all differences from four independent levels. Their sum is
    # exact for every choice of variances. No datum survives differencing.
    a = np.eye(4) - np.roll(np.eye(4), 1, axis=1)
    c = a @ np.diag([1, ratio**2, 1, ratio**2]) @ a.T
    y = a @ np.arange(4)
    free = adjust_linear(a, y, c, allow_singular=True, allow_rank_deficient=True)
    fixed = adjust_linear(
        a, y, c, allow_singular=True, constraints=([[1, 0, 0, 0]], [0])
    )
    assert free.rank == 3 and fixed.rank == 4
    assert free.degrees_of_freedom == fixed.degrees_of_freedom == 0
    assert_allclose(fixed.parameters, np.arange(4), atol=TOL, rtol=0)
    # Eigendecomposition loses absolute precision on the scale of c.
    assert_allclose(fixed.covariance[2, 2], 2, atol=TOL * ratio**2, rtol=0)


@pytest.mark.parametrize("unit", [1.0, 1e-8, 1e8])
def test_exact_level_in_different_gravity_units(unit):
    fixed = adjust_linear([[1]], [unit], [unit**2], constraints=([[1]], [0]))
    exact = adjust_linear([[1], [1]], [unit, 0], [unit**2, 0], allow_singular=True)
    for result in [fixed, exact]:
        assert result.degrees_of_freedom == 1
        assert result.chi_square == pytest.approx(1, rel=TOL)
        assert_allclose(result.parameters, 0, atol=unit * TOL)
        assert_allclose(result.gain[0, 0], 0, atol=TOL)
        assert_allclose(result.covariance, 0, atol=(unit * TOL) ** 2)
