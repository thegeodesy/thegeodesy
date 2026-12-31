"""Ordered synthetic lengths in mm, no frame or epoch dependence.

Allow 1e-12 for roundoff across small well-conditioned dense solves.
"""

import numpy as np
import pytest

from thegeodesy.analysis.contrasts import common_level, correlated_contrasts


@pytest.mark.parametrize("reference", [0, 1, 2])
@pytest.mark.parametrize(
    "basis",
    [[[-1, 1, 0], [-1, 0, 1]], [[1, -1, 0], [-1, 0, 1]], [[0, -1, 1], [2, -1, -1]]],
)
def test_constrained_minimum(reference, basis):
    y = np.array([3.0, 7.0, 2.0])
    v = np.array([[1, 1.5, 0], [1.5, 4, 1], [0, 1, 3]])
    k = np.array(basis)
    s = k @ v @ k.T
    fit = common_level(
        y,
        k,
        s,
        k @ v[:, reference],
        reference=reference,
        reference_variance=v[reference, reference],
    )
    result = correlated_contrasts(k @ y, covariance=s)

    # Solve V w + lambda 1 = 0 and sum(w) = 1 in observation space.
    system = np.ones((4, 4))
    system[:3, :3] = v
    system[3, 3] = 0
    w = np.linalg.solve(system, [0, 0, 0, 1])[:3]
    residual = y - w @ y
    np.testing.assert_allclose(fit.weights, w, rtol=1e-12, atol=1e-12)
    assert fit.value == pytest.approx(w @ y, rel=1e-12)
    assert fit.variance == pytest.approx(w @ v @ w, rel=1e-12)
    assert result.quadratic == pytest.approx(
        residual @ np.linalg.solve(v, residual), rel=1e-12
    )


def test_negative_weight_and_unknown_zero():
    k = np.array([[-1, 1]])
    v = np.array([[1, 1.5], [1.5, 4]])
    s = k @ v @ k.T
    assert s.item() == 2
    c = k @ v[:, 0]
    known = common_level([3, 7], k, s, c, reference=0, reference_variance=1)
    unknown = common_level([13, 17], k, s, c, reference=0)
    np.testing.assert_allclose(known.weights, [1.25, -0.25], rtol=1e-12)
    assert known.variance == pytest.approx(0.875, rel=1e-12)
    assert unknown.variance is None
    assert unknown.value - known.value == pytest.approx(10, abs=1e-12)


def test_opposite_errors_cancel_exactly():
    result = common_level(
        [3, 7], [[-1, 1]], [[4]], [-2], reference=0, reference_variance=1
    )
    assert result.value == 5
    assert result.variance == 0


@pytest.mark.parametrize("k", [[[-1, 1, 0], [2, -2, 0]], [[1, 1, 0], [0, 1, -1]]])
def test_invalid_basis(k):
    with pytest.raises(ValueError):
        common_level([1, 2, 3], k, np.eye(2), [0, 0], reference=0)


def test_indefinite_joint_covariance():
    with pytest.raises(ValueError, match="semidefinite"):
        common_level([1, 2], [[-1, 1]], [[1]], [2], reference=0, reference_variance=1)


def test_small_mode_explains_reference_exactly():
    # S @ [1, -1] = c exactly in binary, so c.T @ inv(S) @ c = 2d.
    d = 7 * 2.0**-29
    fit = common_level(
        [1, 2, 3],
        [[-1, 1, 0], [-1, 0, 1]],
        [[1, 1 - d], [1 - d, 1]],
        [d, -d],
        reference=0,
        reference_variance=2 * d,
    )
    np.testing.assert_array_equal(fit.weights, [1, -1, 1])
    assert fit.value == 2
    assert fit.variance == 0


def test_unrepresentable_unit_response():
    with pytest.raises(ValueError, match="unit sum"):
        common_level(
            [1, 1], [[-1, 1]], [[1]], [1e16], reference=0, reference_variance=1e32
        )


def test_exact_reference_forbids_even_tiny_cross_covariance():
    with pytest.raises(ValueError, match="semidefinite"):
        common_level(
            [1, 1], [[-1, 1]], [[1]], [1e-200], reference=0, reference_variance=0
        )


@pytest.mark.parametrize("a", [1.0, -(2.0**-500), 2.0**450])
def test_exact_common_reading_with_large_opposite_weights(a):
    # c²/S equals the reference variance. All expected values are exact.
    fit = common_level(
        [3, 3],
        [[-a, a]],
        [[a * a]],
        [a * 2.0**52],
        reference=0,
        reference_variance=2.0**104,
    )
    np.testing.assert_array_equal(fit.weights, [2.0**52 + 1, -(2.0**52)])
    assert fit.value == 3
    assert fit.variance == 0


@pytest.mark.parametrize("a", [1.0, -(2.0**450), 2.0**500])
def test_tiny_weight_survives_row_scaling(a):
    # The unscaled solve coefficient can be subnormal or round to zero.
    fit = common_level(
        [0, 2.0**600],
        [[-a, a]],
        [[a * a]],
        [a * 2.0**-600],
        reference=0,
        reference_variance=1,
    )
    assert fit.weights[1] == -(2.0**-600)
    assert fit.value == -1
    assert fit.variance == 1


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_signed_rows_at_separated_scales(order):
    scales = np.array([-(2.0**500), 2.0**-500])
    rows = scales[:, None] * np.array([[-1, 1, 0], [-1, 0, 1]])
    cross = scales * [2.0**-600, -0.5]
    fit = common_level(
        [0, 2.0**600, 4],
        rows[order],
        np.diag(scales[order] ** 2),
        cross[order],
        reference=0,
        reference_variance=1,
    )
    np.testing.assert_array_equal(fit.weights, [0.5, -(2.0**-600), 0.5])
    assert fit.value == 1
    assert fit.variance == 0.75


@pytest.mark.parametrize("power, reading", [(600, 400), (900, 300)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_independent_cross_scale(power, reading, sign):
    # Exact binary products. The coefficient alone would round to zero.
    a = sign * 2.0**power
    fit = common_level(
        [0, 2.0**reading],
        [[-a, a]],
        [[2.0**200]],
        [sign * 2.0**-1000],
        reference=0,
        reference_variance=1,
    )
    assert fit.weights[1] == -(2.0 ** (power - 1200))
    assert fit.value == -(2.0 ** (power + reading - 1200))
    assert fit.variance == 1


@pytest.mark.parametrize("h", [2.0**-537, 2.0**-530, 2.0**-500, 1.0])
def test_reference_boundary(h):
    def fit(ratio):
        return common_level(
            [0, 1], [[-1, 1]], [[1]], [ratio * h], reference=0, reference_variance=h * h
        )

    with pytest.raises(ValueError, match="semidefinite"):
        fit(1.125)
    exact = fit(1)
    assert exact.variance == 0
    assert exact.value == -h
    inside = fit(0.5)
    assert inside.variance == 0.75 * (h * h)
    assert inside.value == -0.5 * h


@pytest.mark.parametrize("unit", [2.0**-30, 1.0, 2.0**400])
def test_simultaneous_unit_change(unit):
    # Independent rows give contributions -1 and +2 in the original unit.
    a = -(2.0**600)
    square = unit**2
    fit = common_level(
        [0, unit * 2.0**600, 4 * unit],
        [[-a, a, 0], [-1, 0, 1]],
        np.diag([2.0**200 * square, square]),
        [-(2.0**-1000) * square, -0.5 * square],
        reference=0,
        reference_variance=square,
    )
    np.testing.assert_array_equal(fit.weights, [0.5, -(2.0**-600), 0.5])
    assert fit.value == unit
    assert fit.variance == 0.75 * square


def test_joint_boundary_with_opposite_signs():
    # Each marginal covariance is admissible. The joint reduction is
    # (3/4)^2 + (3/4)^2 = 9/8 of the smallest positive reference variance.
    h = 2.0**-537
    with pytest.raises(ValueError, match="semidefinite"):
        common_level(
            [0, 1, 2],
            [[-1, 1, 0], [1, 0, -1]],
            np.eye(2),
            [0.75 * h, -0.75 * h],
            reference=0,
            reference_variance=h * h,
        )


@pytest.mark.parametrize("increment, expected", [(2.0**-52, 15 * 2.0**-58), (0, 0)])
def test_variance_near_exact_cancellation(increment, expected):
    # The residual is increment - 49 * 2^-58. Only the negative side
    # falls under the allowance for roundoff in a joint covariance.
    d = 7 * 2.0**-29
    fit = common_level(
        [0, 1],
        [[-1, 1]],
        [[1]],
        [1 + d],
        reference=0,
        reference_variance=1 + 2 * d + increment,
    )
    assert fit.variance == expected


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("multiple", [0, 3])
@pytest.mark.parametrize(
    "values, expected", [([0, 1e60, 0], 0), ([3, -1e60, 6], -1), ([9, 9, 9], 9)]
)
def test_exact_zero_weight_under_row_operations(order, multiple, values, expected):
    # In the original basis b = (1/3, 1), so 3*b[0] - b[1] vanishes.
    transform = np.array([[1, multiple], [0, 1]])[order]
    fit = common_level(
        values,
        transform @ [[-4, 3, 1], [0, -1, 1]],
        transform @ np.diag([3, 1]) @ transform.T,
        transform @ [1, 1],
        reference=0,
        reference_variance=2,
    )
    np.testing.assert_array_equal(fit.weights, [7 / 3, 0, -4 / 3])
    assert fit.value == expected
    assert fit.variance == 2 / 3


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [0, 2, 1, 3, 4], [4, 3, 2, 1, 0]])
@pytest.mark.parametrize("sign", [-1, 1])
def test_cancelling_weights_near_float_limit(order, sign):
    # S is the identity, so only the first two rows contribute. Their
    # weights cancel in pairs even when adjacent partial sums overflow.
    a = sign * 2.0**1023
    rows = a * np.array(
        [[-1, 0, 1, 0, 0], [0, -1, 0, 1, 0], [0, 0, -1, 1, 0], [0, 0, 0, -1, 1]]
    )
    limit = np.finfo(float).max
    for values, expected in (
        ([1] * 5, 1),
        ([-limit] * 4 + [limit], limit),
        ([1, 1, 0, 2.0**-52, 0], sign * limit),
    ):
        fit = common_level(
            np.array(values)[order],
            rows[:, order],
            np.eye(4),
            [1, 1, 0, 0],
            reference=order.index(4),
            reference_variance=2,
        )
        np.testing.assert_array_equal(fit.weights, np.array([a, a, -a, -a, 1])[order])
        assert fit.value == expected
        assert fit.variance == 0


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("total", [None, 1])
def test_skew_cannot_hide_indefinite_covariance(order, total):
    e = 2.0**-50
    s = np.array([[1, 1 + 2 * e], [1 - e, 1]])
    k = np.array([[-1, 1, 0], [-1, 0, 1]])
    for matrix in (s, s.T):
        with pytest.raises(ValueError, match="positive definite"):
            common_level(
                [0, 1, 0],
                k[order],
                matrix[np.ix_(order, order)],
                np.array([1, -1])[order],
                reference=0,
                reference_variance=total,
            )


def test_symmetric_part_preserves_exact_reference_reduction():
    # The symmetric part is I, so c = (1, 0) explains all reference noise.
    e = 2.0**-50
    for sign in (-1, 1):
        fit = common_level(
            [0, 1, 2.0**600],
            [[-1, 1, 0], [-1, 0, 1]],
            [[1, sign * e], [-sign * e, 1]],
            [1, 0],
            reference=0,
            reference_variance=1,
        )
        np.testing.assert_array_equal(fit.weights, [2, -1, 0])
        assert fit.value == -1
        assert fit.variance == 0


@pytest.mark.parametrize("reference", [0, 1])
@pytest.mark.parametrize("scale", [1.0, -(2.0**300)])
def test_nonzero_weight_below_output_range(reference, scale):
    # The other reading alone contributes -2^-600 via a weight of -2^-1200.
    step = 1 - 2 * reference
    with pytest.raises(ValueError, match="floating point range"):
        common_level(
            [0, 2.0**600][::step],
            [[-scale, scale][::step]],
            [[scale**2 * 2.0**200]],
            [scale * 2.0**-1000],
            reference=reference,
            reference_variance=1,
        )


def test_smallest_nonzero_weight_is_representable():
    fit = common_level(
        [0, 2.0**600],
        [[-1, 1]],
        [[2.0**74]],
        [2.0**-1000],
        reference=0,
        reference_variance=1,
    )
    assert fit.weights[1] == -(2.0**-1074)
    assert fit.value == -(2.0**-474)


@pytest.mark.parametrize("a", [1.0, 4.0, 2.0**500, 2.0**1022])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_half_subnormal_pair_mean(a, sign, order):
    # b2 = 1/(1-u/4), b1 = -sign*b2/2. The corrections to the
    # following exact binary answers are far below half an ulp.
    u = 2.0**-1074
    s = np.array([[a * u, sign * a * u], [0, a]])
    for matrix in (s, s.T):
        fit = common_level(
            [0, 2 * a**0.5, 0],
            np.array([[-1, 1, 0], [-1, 0, 1]])[order],
            matrix[np.ix_(order, order)],
            np.array([0, a])[order],
            reference=0,
            reference_variance=2 * a,
        )
        np.testing.assert_array_equal(fit.weights, [2 - sign / 2, sign / 2, -1])
        assert fit.value == sign * a**0.5
        assert fit.variance == a


@pytest.mark.parametrize("scale", [2.0**-1000, 1.0, 2.0**1000])
@pytest.mark.parametrize("sign", [-1, 1])
def test_half_ulp_pivot(scale, sign):
    # Small eigenvalue is exactly 20.5 * 2^-53 times scale.
    h = 2.0**-53
    s = scale * np.array([[1, sign * (1 - 20 * h)], [sign * (1 - 21 * h), 1]])
    for matrix in (s, s.T):
        fit = common_level(
            [0, 2, 1],
            [[-1, 1, 0], [-1, 0, 1]],
            matrix,
            scale * 20.5 * h * np.array([1, -sign]),
            reference=0,
            reference_variance=scale * 42 * h,
        )
        np.testing.assert_array_equal(fit.weights, [2 - sign, -1, sign])
        assert fit.value == sign - 2
        assert fit.variance == scale * h


def test_unrepresentable_level_and_variance():
    u = 2.0**-1074
    with pytest.raises(ValueError, match="floating point range"):
        common_level([0, u], [[-1, 1]], [[2]], [1], reference=0)
    with pytest.raises(ValueError, match="floating point range"):
        common_level(
            [0, 1], [[-1, 1]], [[2 * u]], [u], reference=0, reference_variance=u
        )
