"""Synthetic dimensionless matrices, with no spatial or time convention."""

import decimal

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis import RankError, adjust_linear
from thegeodesy.analysis.design import eliminate_nuisance, inspect_design

# Allow rounding in a short QR projection of coefficients up to four.
ATOL = 64 * np.finfo(float).eps


def test_zero_columns_and_fit_failure():
    a = [[3, 0], [4, 0]]
    result = inspect_design(a)
    assert result.rank == 1
    assert_allclose(result.column_scales, [5, 1], atol=0, rtol=0)
    assert_allclose(
        result.null_space @ result.null_space.T, np.diag([0, 1]), atol=ATOL, rtol=0
    )
    with pytest.raises(RankError) as error:
        adjust_linear(a, [0, 0], [1, 1])
    assert error.value.rank == result.rank
    zero = inspect_design([[0, 0, 0]])
    assert zero.rank == 0
    assert zero.contrasts.shape == (0, 3)
    assert zero.null_space.shape == (3, 3)


@pytest.mark.parametrize(("delta", "rank"), [(1e-7, 1), (4e-6, 2)])
def test_threshold(delta, rank):
    # Unit columns at angle theta have singular ratio tan(theta/2),
    # here delta / (1 + hypot(1, delta)).
    a = [[1, 1], [0, delta]]
    assert inspect_design(a, rcond=1e-6).rank == rank
    assert eliminate_nuisance(a, [1, 0], rcond=1e-6).rank == rank


def test_pivot_mapping_and_shared_target():
    # Equal unit pivots, duplicate nuisance and a target in their span.
    a = [[2, 1, 0, 0, 3], [4, 0, 0, 2, 0], [0, 0, 4, 0, 0]]
    result = eliminate_nuisance(a, [4, 3, 1])
    assert result.rank == 2
    assert result.pivots.tolist() == [1, 3, 4]
    assert result.targets.tolist() == [0, 2]
    assert_allclose(result.residual_design, [[0, 0], [0, 0], [0, 4]], atol=ATOL, rtol=0)


def test_empty_and_zero_nuisance():
    a = [[1, 0], [2, 0]]
    empty = eliminate_nuisance(a, [])
    assert empty.rank == empty.pivots.size == 0
    assert empty.targets.tolist() == [0, 1]
    assert empty.residual_design.tolist() == a
    zero = eliminate_nuisance(a, [1])
    assert zero.rank == 0
    assert zero.residual_design.tolist() == [[1], [2]]


@pytest.mark.parametrize("indices", [[0, 0], [-1], [1], [True], [0.0]])
def test_invalid_indices(indices):
    with pytest.raises(ValueError):
        eliminate_nuisance([[1]], indices)


@pytest.mark.parametrize("a", [[], [[]], [1], [[np.nan]], [[np.inf]]])
def test_invalid_design(a):
    with pytest.raises(ValueError):
        inspect_design(a)


@pytest.mark.parametrize("tol", [0, 1, np.nan])
def test_invalid_tolerance(tol):
    with pytest.raises(ValueError):
        inspect_design([[1]], rcond=tol)


def test_subnormal_squared_norms():
    # Each diagonal entry is its column norm, even when its square rounds.
    for scales in ([1, 1], [2e-162, 2.6e-162]):
        design = np.diag(scales)
        result = inspect_design(design, rcond=0.9)
        assert_allclose(result.column_scales, scales, rtol=0, atol=0)
        assert result.rank == 2
        assert eliminate_nuisance(design, [0, 1], rcond=0.9).rank == 2


def test_shared_target_with_unrepresentable_norm():
    # Compare in units of the target amplitude for the short QR projection.
    amplitude = 1.4e308
    with np.errstate(over="raise", invalid="raise"):
        result = eliminate_nuisance([[1, amplitude], [1, amplitude]], [0])
    assert_allclose(result.residual_design / amplitude, 0, atol=ATOL, rtol=0)


def test_projection_at_norm_limit():
    amplitude = np.finfo(float).max / np.sqrt(3)
    with np.errstate(over="raise", invalid="raise"):
        result = eliminate_nuisance([[1, amplitude]] * 3, [0])
    assert_allclose(result.residual_design / amplitude, 0, atol=ATOL, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_projection_preserves_weak_rows(reverse):
    # The first pivot removes one row. The second subtracts the mean
    # of two weak rows. All reference differences are exact binary halves.
    tiny = np.finfo(float).smallest_subnormal
    a = np.array(
        [[1, 0, 1.4e308, 0], [0, 1, 1e-30, 4 * tiny], [0, 1, 0, 0], [0, 0, 1e-30, tiny]]
    )
    expected = np.array([[0, 0], [5e-31, 2 * tiny], [-5e-31, -2 * tiny], [1e-30, tiny]])
    if reverse:
        a = a[::-1, [0, 1, 3, 2]]
        expected = expected[::-1, ::-1]
    result = eliminate_nuisance(a, [1, 0])
    assert result.rank == 2
    np.testing.assert_array_equal(result.residual_design, expected)


def test_untouched_row():
    result = eliminate_nuisance([[1, 1.4e308], [0, 1e-30]], [0])
    assert result.residual_design.tolist() == [[0], [1e-30]]


@pytest.mark.parametrize("scale", [1e-310, np.finfo(float).smallest_subnormal])
def test_subnormal_null_direction(scale):
    result = inspect_design([[scale, scale]])
    assert result.rank == 1
    assert np.isfinite(result.null_space).all()
    direction = result.null_space[:, 0]
    direction = direction / np.linalg.norm(direction)
    assert_allclose(
        np.outer(direction, direction), [[0.5, -0.5], [-0.5, 0.5]], atol=ATOL, rtol=0
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_subnormal_pivot_geometry(reverse):
    # Orthogonal unit columns have singular ratio one at either scale.
    a = np.array([[1, 0], [1, 0], [0, 1]], dtype=float)
    if reverse:
        a = a[:, ::-1]
    reference = eliminate_nuisance(a, [0, 1], rcond=0.9)
    for scale in (1, np.finfo(float).smallest_subnormal):
        result = inspect_design(a * scale, rcond=0.9)
        block = eliminate_nuisance(a * scale, [1, 0], rcond=0.9)
        assert result.rank == block.rank == 2
        np.testing.assert_array_equal(block.pivots, reference.pivots)
        assert np.linalg.matrix_rank(result.contrasts) == 2


@pytest.mark.parametrize("weights", [[1] * 5, [2, 1, 3, 1, 2]])
@pytest.mark.parametrize("scale", [np.finfo(float).smallest_subnormal, 1.0, 2.0**1020])
def test_extreme_sum(weights, scale):
    # The sole estimable sum fixes the complementary null projector.
    row = np.array(weights, dtype=float)
    unit = row / np.linalg.norm(row)
    result = inspect_design([scale * row])
    assert result.rank == 1
    contrast = result.contrasts[0]
    assert np.linalg.norm(contrast) > 0
    direction = contrast / np.linalg.norm(contrast)
    assert_allclose(direction * (direction @ row), row, atol=ATOL, rtol=0)
    assert np.linalg.matrix_rank(result.null_space) == 4
    null, _ = np.linalg.qr(result.null_space)
    assert_allclose(null @ null.T, np.eye(5) - np.outer(unit, unit), atol=ATOL, rtol=0)


def test_unrepresentable_basis_range():
    limits = np.finfo(float)
    with pytest.raises(ValueError, match="original coordinates"):
        inspect_design([[limits.smallest_subnormal, limits.max]])


def test_unequal_subnormal_norms():
    # The third column is the sum of the first two. Its norm sqrt(3)
    # and the first norm sqrt(2) round differently in subnormal units.
    a = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
    direction = np.array([1, 1, -1])
    pivots = eliminate_nuisance(a, range(3)).pivots
    for scale in (1, np.finfo(float).smallest_subnormal):
        result = inspect_design(a * scale)
        block = eliminate_nuisance(a * scale, range(3))
        assert result.rank == block.rank == 2
        np.testing.assert_array_equal(block.pivots, pivots)
        null = result.null_space[:, 0]
        null = null / np.linalg.norm(null)
        assert_allclose(
            np.outer(null, null), np.outer(direction, direction) / 3, atol=ATOL, rtol=0
        )
        assert_allclose(result.contrasts @ direction, 0, atol=ATOL, rtol=0)


@pytest.mark.parametrize("amplitude", [0, 2**32, 1e20, 2.0**1020])
@pytest.mark.parametrize("rows", [[0, 1, 2, 3], [1, 0, 2, 3]])
def test_independent_means(amplitude, rows):
    a = np.array([[0, 1, amplitude], [1, 0, 1], [1, 0, 0], [0, 1, amplitude]])
    result = eliminate_nuisance(a[rows], [0, 1])
    assert result.rank == 2
    # Each pair loses its own mean, irrespective of the other pair's scale.
    expected = np.array([0, 0.5, -0.5, 0])
    assert_allclose(result.residual_design[:, 0], expected[rows], atol=ATOL, rtol=0)


@pytest.mark.parametrize("columns", [[0, 1, 2], [2, 0, 1]])
def test_offset_and_dependent_groups(columns):
    # Mean offset + 1/3 cannot be represented at this scale.
    offset = 2.0**52
    a = np.array(
        [
            [1, 2, 0, offset + 1],
            [0, 0, 1, 3],
            [1, 2, 0, offset],
            [0, 0, 1, 1],
            [1, 2, 0, offset],
            [0, 0, 0, 7],
        ]
    )
    result = eliminate_nuisance(a[:, [*columns, 3]], range(3))
    assert result.rank == 2
    expected = [2 / 3, 1, -1 / 3, -1, -1 / 3, 7]
    assert_allclose(result.residual_design[:, 0], expected, atol=ATOL, rtol=0)


def test_global_cutoff_across_groups():
    # Singular values sqrt(2), 1 and 0. Only the first pivot is retained.
    a = [[1, 1, 0, 3], [0, 0, 1, 5]]
    result = eliminate_nuisance(a, range(3), rcond=0.9)
    assert result.rank == 1
    assert result.pivots[0] == 0
    assert result.residual_design.tolist() == [[0], [5]]


def test_overlapping_pivots_with_separate_pair():
    # On the first three rows the constant and slope leave the second
    # difference direction (1, -2, 1), with squared norm six.
    offset = 2.0**52
    a = [
        [1, -1, 0, offset + 1],
        [1, 0, 0, offset],
        [1, 1, 0, offset],
        [0, 0, 2, 1e20],
        [0, 0, 2, 1e20],
    ]
    result = eliminate_nuisance(a, [2, 0, 1])
    assert result.rank == 3
    expected = np.array([1, -2, 1, 0, 0]) / 6
    assert_allclose(result.residual_design[:, 0], expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("offset", [0, 2.0**-100, 2.0**32, 1e20, 2.0**1000])
@pytest.mark.parametrize(
    "mix",
    [
        [[1, 1], [1, -1]],
        [[1, 1], [-1, 1]],
        [[2, -3], [5, 4]],
        [[1, 1, 2], [1, -1, 0]],
        [[1, 1], [1, 1 + 2.0**-36]],
    ],
)
@pytest.mark.parametrize("rows", [[0, 1, 2, 3, 4], [3, 2, 4, 0, 1]])
def test_mixed_nuisance_means(offset, mix, rows):
    # All mixes span the two pair indicators. Shifting either pair by
    # a fitted component leaves its signed half-difference unchanged.
    indicators = np.array([[1, 0], [0, 1], [0, 1], [1, 0], [0, 0]])
    block = indicators @ mix
    targets = [[offset, 4], [1, offset], [0, offset], [offset, 3], [7, -2]]
    design = np.column_stack((block, targets))
    result = eliminate_nuisance(design[rows], range(block.shape[1]))
    assert result.rank == 2
    expected = np.array([[0, 0.5], [0.5, 0], [-0.5, 0], [0, -0.5], [7, -2]])
    assert_allclose(result.residual_design, expected[rows], atol=ATOL, rtol=0)


@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e100])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize("reverse", [False, True])
def test_original_coordinate_bases(scale, order, reverse):
    # Row two isolates parameter three, whatever its coefficient.
    a = np.array([[1, 1, scale], [0, 0, scale]])[:, order]
    result = inspect_design(a[::-1] if reverse else a)
    assert result.rank == 2
    direction = np.array([1, -1, 0])[order]
    expected = np.outer(direction, direction) / 2
    v = result.null_space
    assert_allclose(v @ v.T / (v.T @ v), expected, atol=ATOL, rtol=0)
    assert_allclose(a @ v, 0, atol=ATOL, rtol=0)
    rows, _ = np.linalg.qr(result.contrasts.T)
    assert_allclose(rows @ rows.T, np.eye(3) - expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_several_free_parameters(scale):
    # Two independent sums and an isolated parameter. No change of units
    # is applied to the computed bases before forming the projectors.
    a = np.array([[1, 1, scale, 0, 0], [0, 0, scale, 0, 0], [0, 0, scale, 1, 1]])
    result = inspect_design(a)
    assert result.rank == 3
    free = np.array([[1, -1, 0, 0, 0], [0, 0, 0, 1, -1]])
    expected = free.T @ free / 2
    assert np.linalg.matrix_rank(result.contrasts) == 3
    assert np.linalg.matrix_rank(result.null_space) == 2
    null, _ = np.linalg.qr(result.null_space)
    rows, _ = np.linalg.qr(result.contrasts.T)
    assert_allclose(null @ null.T, expected, atol=ATOL, rtol=0)
    assert_allclose(rows @ rows.T, np.eye(5) - expected, atol=ATOL, rtol=0)
    assert_allclose(a @ result.null_space, 0, atol=ATOL, rtol=0)


def test_genuine_small_component():
    # Row two gives z = -s*y. Thus x = (s**2 - 1)*y rounds to -y.
    s = 1e-20
    result = inspect_design([[1, 1, s], [0, s * s, s]])
    v = result.null_space[:, 0]
    assert_allclose(v / v[1], [-1, 1, -s], atol=0, rtol=ATOL)


def test_truncated_contrast():
    # Equal column norms make the leading right singular vector the sum.
    result = inspect_design([[1, 1], [1e-8, -1e-8]], rcond=1e-6)
    assert result.rank == 1
    v = result.null_space[:, 0]
    assert_allclose(v / v[0], [1, -1], atol=ATOL, rtol=0)


@pytest.mark.parametrize("scale", [1.0, 1e-20, 1e100, 1e-100])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
@pytest.mark.parametrize(
    "delta, cutoff, rank",
    [(1e-8, 1e-6, 2), (1e-8, 1e-10, 3), (1e-8, None, 3), (1e-18, None, 2)],
)
def test_truncated_projectors(scale, order, delta, cutoff, rank):
    # Exchange symmetry isolates the difference with singular value
    # sqrt(2)*delta/hypot(1, delta). Duplicate the block for a repeated pair.
    block = np.array([[1, 1, scale], [delta, -delta, 0], [0, 0, scale]])
    design = np.kron(np.eye(2), block[:, order])
    result = inspect_design(design, rcond=cutoff)
    assert result.rank == 2 * rank
    difference = np.array([1, -1, 0])[order]
    expected = np.kron(np.eye(2), np.outer(difference, difference) / 2)
    if rank == 3:
        expected.fill(0)
    _check_projectors(result, expected)


def _check_projectors(result, expected):
    for basis, target in (
        (result.null_space, expected),
        (result.contrasts.T, np.eye(len(expected)) - expected),
    ):
        if basis.size:
            assert np.linalg.matrix_rank(basis) == basis.shape[1]
        q, _ = np.linalg.qr(basis)
        assert_allclose(q @ q.T, target, atol=ATOL, rtol=0)


@pytest.mark.parametrize("s", [1e-20, 1e-60])
@pytest.mark.parametrize("coupling", [0, 1, -2])
def test_truncated_small_coupling(s, coupling):
    # With the middle row removed, rows one and three give
    # x = -(1-coupling*s)*y and z = -coupling*y. The middle row perturbs
    # the Gram matrix by O(1e-18). By exchange symmetry its contribution
    # to the scaled third component is also proportional to coupling*s.
    a = [[1, 1, s], [1e-9, -1e-9, 0], [0, coupling * s, s]]
    result = inspect_design(a, rcond=1e-6)
    assert result.rank == 2
    direction = np.array([1, -1, coupling])
    _check_projectors(result, np.outer(direction, direction) / (direction @ direction))


@pytest.mark.parametrize("delta, cutoff", [(0, None), (1e-18, None), (1e-8, 1e-6)])
def test_decimal_context_isolation(delta, cutoff, monkeypatch):
    # The normalised Gram matrix has equal diagonals, so its leading
    # direction is the sum. Undoing column scaling gives the contrast
    # [hypot(1, delta), 100] and the perpendicular null direction below.
    direction = np.array([1, -np.hypot(1, delta) / 100])
    expected = np.outer(direction, direction) / (direction @ direction)
    with decimal.localcontext() as caller:
        caller.prec = 3
        caller.Emin, caller.Emax = -2, 2
        caller.rounding = decimal.ROUND_UP
        caller.flags[decimal.Subnormal] = True
        for signal in (decimal.Inexact, decimal.Rounded, decimal.Underflow):
            caller.traps[signal] = True
        before = repr(caller)
        # A fresh Context with omitted fields can inherit mutable defaults.
        defaults = decimal.DefaultContext
        for field in ("prec", "Emin", "Emax", "rounding"):
            monkeypatch.setattr(defaults, field, getattr(caller, field))
        monkeypatch.setitem(defaults.traps, decimal.Inexact, True)

        result = inspect_design([[1, 100], [delta, 0]], rcond=cutoff)

        assert decimal.getcontext() is caller
        assert repr(caller) == before
    assert result.rank == 1
    _check_projectors(result, expected)
