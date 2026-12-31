"""Synthetic millimetre differences. Small dense solves allow 1e-12 relative error."""

from decimal import ROUND_UP, Inexact, localcontext
from math import erfc, exp, pi, sqrt

import numpy as np
import pytest

from thegeodesy.analysis.contrasts import common_level, correlated_contrasts


@pytest.mark.parametrize("scale", [1e-80, 1, 1e80])
def test_scaled_pair(scale):
    # Lower factor [[2, 0], [1, 3]] scales by row, giving (1, -2).
    d = [2 * scale, -5]
    s = [[4 * scale**2, 2 * scale], [2 * scale, 10]]
    result = correlated_contrasts(d, covariance=s)
    np.testing.assert_allclose(result.whitened, [1, -2], rtol=1e-12)
    assert result.dof == 2
    assert result.quadratic == pytest.approx(5, rel=1e-12)
    assert result.probability == pytest.approx(np.exp(-2.5), rel=1e-12)


def test_metric_has_no_null_distribution():
    for metric in (2, 2 * np.eye(2)):
        result = correlated_contrasts([1, 3], metric=metric)
        assert result.quadratic == pytest.approx(5, rel=1e-12)
        assert result.probability is None
    with pytest.raises(ValueError):
        correlated_contrasts([1], covariance=1)
    with pytest.raises(ValueError):
        correlated_contrasts([1], covariance=[[1]], metric=1)


@pytest.mark.parametrize(
    "s",
    [
        [[0, 0], [0, 1]],
        [[1, 1], [1, 1]],
        [[1, 2], [2, 1]],
        [[1, 0], [1, 1]],
        [[1, np.nan], [0, 1]],
        [[1]],
        [[1, 1], [1, 1 + 2e-16]],
    ],
)
def test_invalid_even_for_zero_differences(s):
    with pytest.raises(ValueError):
        correlated_contrasts([0, 0], covariance=s)


def test_resolved_small_mode():
    delta = 2.0**-20
    result = correlated_contrasts([1, -1], covariance=[[1, 1 - delta], [1 - delta, 1]])
    # Condition number about two million amplifies binary64 error.
    assert result.quadratic == pytest.approx(2 / delta, rel=1e-9)


@pytest.mark.parametrize("model", ["covariance", "metric"])
@pytest.mark.parametrize("scale", [1.0, 2.0**400])
def test_skew_cannot_hide_negative_mode(model, scale):
    # The quadratic form along (1, -1) is -e before row scaling.
    e = 2.0**-50
    s = np.array([[scale**2, scale * (1 + 2 * e)], [scale * (1 - e), 1]])
    for matrix in (s, s.T):
        with pytest.raises(ValueError, match="positive definite"):
            correlated_contrasts([scale, -1], **{model: matrix})


def test_whiten_symmetric_part_of_roundoff_skew():
    # Opposing off-diagonal errors cancel exactly.
    e = 2.0**-50
    for sign in (-1, 1):
        s = [[1, sign * e], [-sign * e, 1]]
        result = correlated_contrasts([1, -1], covariance=s)
        np.testing.assert_array_equal(result.whitened, [1, -1])
        assert result.quadratic == 2


@pytest.mark.parametrize("scale", [2.0**-1000, 1.0, 2.0**1000])
@pytest.mark.parametrize("sign", [-1, 1])
def test_whiten_half_ulp_pivot(scale, sign):
    # Along the small mode the inverse acts by 1/(20.5 * 2^-53).
    h = 2.0**-53
    s = scale * np.array([[1, sign * (1 - 20 * h)], [sign * (1 - 21 * h), 1]])
    d = scale**0.5 * 2.0**-26 * np.array([1, -sign])
    q = 4 / 20.5
    for matrix in (s, s.T):
        result = correlated_contrasts(d, covariance=matrix)
        assert result.dof == 2
        assert result.quadratic == pytest.approx(q, rel=1e-12, abs=0)
        assert result.probability == pytest.approx(np.exp(-q / 2), rel=1e-12, abs=0)


def test_whiten_half_subnormal_mean():
    # First standardised difference is one. The second subtracts
    # (u/2)/sqrt(u) before division by sqrt(1-u/4), which rounds to one.
    u = 2.0**-1074
    s = np.array([[u, u], [0, 1]])
    for matrix in (s, s.T):
        result = correlated_contrasts([u**0.5, 0], covariance=matrix)
        np.testing.assert_array_equal(result.whitened, [1, -(2.0**-538)])
        assert result.quadratic == 1


@pytest.mark.parametrize("gap", [7, 8])
def test_exact_mean_at_rank_cutoff(gap):
    # Gaps of 7.5 and 8.5 half-epsilons both round to 8. Only the
    # latter exceeds 2 eps times the large eigenvalue.
    h = 2.0**-53
    s = [[1, 1 - gap * h], [1 - (gap + 1) * h, 1]]
    if gap == 7:
        with pytest.raises(ValueError, match="positive definite"):
            correlated_contrasts([0, 0], covariance=s)
    else:
        assert correlated_contrasts([0, 0], covariance=s).quadratic == 0


def test_unrepresentable_quadratic():
    with pytest.raises(ValueError, match="floating point range"):
        correlated_contrasts([2.0**-600, 0], covariance=[[1, 2.0**-52], [0, 1]])


@pytest.mark.parametrize("model", ["covariance", "metric"])
@pytest.mark.parametrize(
    "scales", [(1, 1), (2.0**400, 2.0**400), (2.0**-400, 2.0**400)]
)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_same_mean_near_rank_cutoff(model, scales, sign, reverse):
    # Before row scaling the small eigenvalue is 7 - b. Hence
    # Q = 2 t² / (7 - b) = 1/16, with two-row Gaussian tail exp(-1/32).
    t = 2.0**-26
    b = 7 - 2.0**-47
    order = [1, 0] if reverse else [0, 1]
    d = (t * np.array([1, -sign]) * scales)[order]
    for x in (0, 2.0**-50):
        s = np.array([[7, sign * (b + x)], [sign * (b - x), 7]])
        scaled = (s * np.outer(scales, scales))[np.ix_(order, order)]
        result = correlated_contrasts(d, **{model: scaled})
        assert result.quadratic == pytest.approx(1 / 16, rel=1e-12, abs=0)
        if model == "covariance":
            assert result.probability == pytest.approx(
                np.exp(-1 / 32), rel=1e-12, abs=0
            )
        else:
            assert result.probability is None
        if x == 0:
            baseline = result.whitened
        else:
            np.testing.assert_array_equal(result.whitened, baseline)


@pytest.mark.parametrize("leading", [[], [2.0**-537]])
def test_round_only_total_squared_norm(leading):
    # Four squares of 2^-538 together supply one binary64 subnormal unit.
    d = leading + [2.0**-538] * 4
    identity = np.eye(len(d))
    for model in ({"covariance": identity}, {"metric": identity}, {"metric": 1}):
        result = correlated_contrasts(d, **model)
        np.testing.assert_array_equal(result.whitened, d)
        assert result.quadratic == (1 + len(leading)) * 2.0**-1074


def test_total_squared_norm_overflows():
    # Each square fits in binary64, but their sum is 2^1024.
    with pytest.raises(ValueError, match="Quadratic form exceeds"):
        correlated_contrasts([2.0**511] * 4, covariance=np.eye(4))


@pytest.mark.parametrize(("a", "steps"), [(5.0, 7), (13.0, 10)])
def test_three_row_cutoff(a, steps):
    # The small eigenvalue in units of epsilon is 28/5 or 80/13.
    b = a - steps * np.spacing(a)
    s = [[a, b, 0], [b, a, 0], [0, 0, 1]]
    d = [2.0**-24, -(2.0**-24), 0]
    k = np.c_[-np.ones(3), np.eye(3)]

    def fit():
        return common_level([0] * 4, k, s, [0] * 3, reference=0, reference_variance=1)

    if a == 5:
        for model in ("covariance", "metric"):
            with pytest.raises(ValueError, match="positive definite"):
                correlated_contrasts(d, **{model: s})
        with pytest.raises(ValueError, match="positive definite"):
            fit()
        return

    result = correlated_contrasts(d, covariance=s)
    assert result.dof == 3
    assert result.quadratic == correlated_contrasts(d, metric=s).quadratic == 0.4
    # Half-integer incomplete gamma recurrence, allowing tail rounding.
    x = sqrt(0.2)
    assert result.probability == pytest.approx(
        erfc(x) + 2 * x * exp(-0.2) / sqrt(pi), rel=2e-15, abs=0
    )
    level = fit()
    assert (level.value, level.variance) == (0, 1)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 1, 3, 0]])
@pytest.mark.parametrize("step", [-1, 0, 1])
def test_dense_scaled_cutoff(order, step):
    # Eigenvalues before row scaling are a-b (three times) and a+3b.
    # At step zero these are 4r and 4, exactly at the strict cutoff.
    r = 4 * np.finfo(float).eps
    a, b = 1 + 3 * r, 1 - r + step * 2.0**-53
    base = np.full((4, 4), b)
    np.fill_diagonal(base, a)
    scale = np.array([2.0**-100, 4, 2.0**80, 0.5])
    s = (base * np.outer(scale, scale))[np.ix_(order, order)]
    k = (np.c_[-np.ones(4), np.eye(4)] * scale[:, None])[order]
    c = (base[:, 0] * scale)[order]
    t = 2.0**-24
    d = (scale * [t, -t, 0, 0])[order]

    def fit():
        return common_level([2, 3, 1, 2, 2], k, s, c, reference=0, reference_variance=2)

    with localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = ROUND_UP
        ctx.traps[Inexact] = True
        if step >= 0:
            for model in ("covariance", "metric"):
                with pytest.raises(ValueError, match="positive definite"):
                    correlated_contrasts(d, **{model: s})
            with pytest.raises(ValueError, match="positive definite"):
                fit()
            return

        result = correlated_contrasts(d, covariance=s)
        metric = correlated_contrasts(d, metric=s)
        level = fit()

    q = 2 * t * t / (a - b)
    assert result.quadratic == metric.quadratic == q
    assert metric.probability is None
    assert result.probability == pytest.approx(
        (1 + q / 2) * exp(-q / 2), rel=2e-15, abs=0
    )
    # c selects the first unscaled difference, with variance a.
    assert (level.value, level.variance) == (1, 2 - a)
    np.testing.assert_array_equal(level.weights, [2, -1, 0, 0, 0])


@pytest.mark.parametrize("step", [-1, 0, 1])
def test_non_dyadic_largest_eigenvalue(step):
    # The first block gives lambda_max = 7/3. The second gives
    # lambda_min = 14 eps at equality, so no dyadic shift hits the root.
    s = np.eye(6)
    s[:3, :3] = 2 + np.eye(3)
    s[3, 4] = s[4, 3] = 1 - (14 + step) * np.finfo(float).eps
    if step > 0:
        assert correlated_contrasts([0] * 6, covariance=s).quadratic == 0
    else:
        with pytest.raises(ValueError, match="positive definite"):
            correlated_contrasts([0] * 6, covariance=s)


def test_two_row_survival():
    result = correlated_contrasts([36, 12], covariance=np.eye(2))
    assert result.quadratic == 1440
    assert result.probability == exp(-720)


@pytest.mark.parametrize(
    "rows, first, expected",
    [
        (1, 38, 5.7708567e-316),
        (1, 38.5, 5e-324),
        (1, 38.625, 0.0),
        (3, 38, 8.34465085196e-313),
        (4, 38.75, 5e-324),
        (4, 39, 0.0),
        (5, 38, 4.02212555523603e-310),
        (6, 38, 7.188387752970156e-309),
    ],
)
def test_rounded_survival(rows, first, expected):
    # Regularised upper incomplete gamma at (rows/2, first**2/2),
    # independently evaluated with mpmath 1.3.0 at 100 decimal digits.
    d = [first] + [0] * (rows - 1)
    with localcontext() as context:
        context.traps[Inexact] = True
        assert correlated_contrasts(d, covariance=np.eye(rows)).probability == expected
    assert correlated_contrasts(d, metric=1).probability is None


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "rows, a, b, lower, steps",
    [
        (2, 1, 5, 1.118033988749895, 35),
        (2, 6, 6, 4.199999999999999, 24),
        (3, 2, 38, 6.102458520956943, 52),
        (4, 2, 11, 3.283291031876401, 75),
    ],
)
def test_scaled_skew_boundary(rows, a, b, lower, steps, reverse, sign):
    # In units of spacing(lower), steps is the last allowed integer.
    unit = np.spacing(lower)
    limit_squared = (8 * rows * np.finfo(float).eps / unit) ** 2 * a * b
    assert steps**2 <= limit_squared < (steps + 1) ** 2
    k = np.c_[-np.ones(rows), np.eye(rows)]
    values = np.eye(rows)[0]
    for extra in (0, 1):
        s = np.eye(rows)
        s[0, 0], s[1, 1] = a, b
        s[0, 1] = sign * (lower + (steps + extra) * unit)
        s[1, 0] = sign * lower
        if reverse:
            s = s[::-1, ::-1]
        if extra:
            with pytest.raises(ValueError, match="symmetric"):
                correlated_contrasts(values, covariance=s)
            with pytest.raises(ValueError, match="symmetric"):
                correlated_contrasts(values, metric=s)
            with pytest.raises(ValueError, match="symmetric"):
                common_level([0, *values], k, s, np.zeros(rows), reference=0)
        else:
            correlated_contrasts(values, covariance=s)
            correlated_contrasts(values, metric=s)
            common_level([0, *values], k, s, np.zeros(rows), reference=0)
