"""Signed displacements in mm or m on one axis without epoch dependence.

Allow 64 double precision rounding units for sums and square roots.
Compare exact choices and missing results directly.
"""

from collections import UserList, deque

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from thegeodesy import u
from thegeodesy.analysis.means import (
    covariance_mean,
    equal_weight_mean,
    inverse_variance_mean,
)
from thegeodesy.metrology import Quantity, Source

TOL = 64 * np.finfo(float).eps


def test_independent_readings_and_order():
    x = Quantity([0, 10] * u.mm, uncertainty=[1, 2])
    arithmetic = equal_weight_mean(x)
    assert arithmetic.weights == (0.5, 0.5)
    assert arithmetic.estimate.nominal == 5 * u.mm
    assert_allclose(arithmetic.external_uncertainty.m_as(u.mm), 5, rtol=TOL)
    assert_allclose(
        arithmetic.propagated_uncertainty.m_as(u.mm), np.sqrt(5) / 2, rtol=TOL
    )

    # Relative precisions 4:1. Weighted scatter (4*4 + 64)/5 = 16.
    for group, scales, weights in [
        (x, [1, 2], (0.8, 0.2)),
        (x[::-1], [2, 1], (0.2, 0.8)),
    ]:
        result = inverse_variance_mean(group, scales)
        assert result.weights == weights
        assert result.degrees_of_freedom == 1
        assert result.estimate.nominal == 2 * u.mm
        assert_allclose(result.external_uncertainty.m_as(u.mm), 4, rtol=TOL)
        assert_allclose(
            result.propagated_uncertainty.m_as(u.mm), 2 / np.sqrt(5), rtol=TOL
        )


def test_signed_common_calibration():
    common = Source("calibration", True)
    noise = Source("readings", True)
    x = Quantity.from_responses(
        [0, 10] * u.mm, {noise: np.diag([1, 2]), common: [[-3], [-3]]}
    )
    result = inverse_variance_mean(x, [1, 2])
    effects = result.estimate.responses
    assert effects[common][0, 0] == -3
    assert_allclose(effects[noise].toarray(), [[0.8, 0.4]], rtol=TOL)
    assert_allclose(result.propagated_uncertainty.m_as(u.mm) ** 2, 9.8, rtol=TOL)
    assert_allclose(result.external_uncertainty.m_as(u.mm), 4, rtol=TOL)


def test_missing_and_zero_scatter():
    single = inverse_variance_mean(Quantity([-7] * u.mm, uncertainty=2), [2])
    assert single.weights == (1,)
    assert single.degrees_of_freedom == 0
    assert single.external_uncertainty is None
    assert single.propagated_uncertainty == 2 * u.mm
    pair = equal_weight_mean(Quantity([4, 4] * u.mm))
    assert pair.external_uncertainty == 0 * u.mm
    assert pair.propagated_uncertainty is None
    assert pair.estimate.uncertainty.missing


@pytest.mark.parametrize(
    "scales", [None, [None, 2], [0, 2], [-1, 2], [1], [1, np.nan], [np.inf, 2], [-1]]
)
def test_invalid_scales(scales):
    with pytest.raises((TypeError, ValueError)):
        inverse_variance_mean(Quantity([1] if scales == [-1] else [1, 2]), scales)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_extreme_scales(scale):
    # The smaller weight is 1/(10**16 + 1), even when raw squares fail.
    result = inverse_variance_mean(Quantity([0, 10] * u.mm), [scale, scale * 1e8])
    assert_allclose(result.weights[1], 1e-16, rtol=TOL)
    assert_allclose(result.external_uncertainty.m_as(u.mm), 1e-7, rtol=TOL)
    assert result.propagated_uncertainty is None


@pytest.mark.parametrize("values", [[1e16, 1, -1e16], [1, 1e16, -1e16]])
def test_equal_mean_cancellation(values):
    # The two large readings cancel exactly before division.
    result = equal_weight_mean(Quantity(values * u.m))
    assert result.estimate.nominal == (1 / 3) * u.m


def test_equal_mean_extreme_range():
    # For two readings the external uncertainty is half their separation.
    with np.errstate(over="raise"):
        result = equal_weight_mean(Quantity([1e308, -1e308] * u.m))
    assert result.estimate.nominal == 0 * u.m
    assert result.degrees_of_freedom == 1
    assert_allclose(result.external_uncertainty.m_as(u.m), 1e308, rtol=TOL)


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2], [2, 1, 0]])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("ratio", [1, 2])
def test_weighted_cancellation(order, sign, ratio):
    # Relative weights 1:1:ratio² cancel the first and last terms.
    readings = sign * np.array([1e16 * ratio**2, 1, -1e16])[order]
    scales = np.array([ratio, ratio, 1])[order]
    result = inverse_variance_mean(Quantity(readings * u.m, uncertainty=scales), scales)
    assert result.estimate.nominal == sign / (2 + ratio**2) * u.m
    assert result.degrees_of_freedom == 2


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_weighted_extremes(ratio, sign):
    scales = [1, ratio]
    x = Quantity([1e308, sign * 1e308] * u.m, uncertainty=scales)
    with np.errstate(over="raise", invalid="raise"):
        result = inverse_variance_mean(x, scales)
    # Two-point external uncertainty is separation times sqrt(w1*w2).
    expected = (ratio**2 + sign) / (ratio**2 + 1) * 1e308
    external = (1 - sign) * ratio / (ratio**2 + 1) * 1e308
    assert_allclose(result.estimate.nominal.m_as(u.m), expected, rtol=TOL)
    assert_allclose(result.external_uncertainty.m_as(u.m), external, rtol=TOL)
    assert result.degrees_of_freedom == 1


@pytest.mark.parametrize("order", [[0, 1, 2], [0, 2, 1], [2, 1, 0]])
def test_inverse_variance_ratio_before_rounding(order):
    scales = np.array([3, 3, 1])[order]
    readings = np.array([9e16, 1, -1e16])[order]
    result = inverse_variance_mean(Quantity(readings * u.m, uncertainty=scales), scales)
    assert result.estimate.nominal == (1 / 11) * u.m
    assert_allclose(
        result.external_uncertainty.m_as(u.m), 1e16 * np.sqrt(45 / 11), rtol=TOL
    )


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("large", [1e16, 1e300])
@pytest.mark.parametrize("order", [[0, 1, 2], [0, 2, 1]])
def test_signed_remainder(known, large, order):
    source = Source("offset", known)
    column = np.array([large, 1, -large])[order, None]
    values = Quantity.from_responses([0, 0, 0] * u.m, {source: column})
    result = equal_weight_mean(values)
    assert result.estimate.responses[source][0, 0] == 1 / 3
    assert result.propagated_uncertainty == ((1 / 3) * u.m if known else None)


@pytest.mark.parametrize("middle", [0, 1, -1])
def test_weighted_unknown_direction(middle):
    unknown = Source("offset", False)
    common = Source("reference", True)
    values = Quantity.from_responses(
        [0, 0, 0] * u.m, {unknown: [[9e16], [middle], [-1e16]], common: [[-3]] * 3}
    )
    result = inverse_variance_mean(values, [3, 3, 1])
    assert result.estimate.responses[unknown][0, 0] == middle / 11
    assert result.estimate.responses[common][0, 0] == -3
    assert result.estimate.uncertainty.missing == (("offset",) if middle else ())
    assert result.propagated_uncertainty == (None if middle else 3 * u.m)


def test_sparse_directions_at_extreme_scales():
    source = Source("basis", True)
    last = 10**6
    matrix = csr_matrix(
        (
            [9 * 2.0**500, 1e-200, -(2.0**500), -3, -3, -3],
            ([0, 1, 2, 0, 1, 2], [last, last, last, 0, 0, 0]),
        ),
        shape=(3, last + 1),
    )
    # Use exact binary multiples so the large products cancel.
    values = Quantity.from_responses([0, 0, 0] * u.m, {source: matrix})
    result = inverse_variance_mean(values, [3, 3, 1])
    row = result.estimate.responses[source]
    assert row.shape == (1, last + 1)
    assert row.nnz == 2
    assert row[0, 0] == -3
    assert row[0, last] == 1e-200 / 11


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("step", [1, -1])
def test_small_weight_signed_response(known, step):
    source = Source("unknown", known)
    scales = [1, 1e100][::step]
    for unit in (u.m, u.mm):
        values = Quantity.from_responses(
            [0, 1][::step] * unit, {source: [[0], [1e-200]][::step]}
        )
        with pytest.raises(ValueError, match="Response underflow"):
            inverse_variance_mean(values, scales)
        # The same small weight can carry a representable negative effect.
        values = Quantity.from_responses(
            [0, 1][::step] * unit, {source: [[0], [-1e-100]][::step]}
        )
        result = inverse_variance_mean(values, scales)
        assert result.weights == (1, 1e-200)[::step]
        assert result.estimate.nominal == 1e-200 * unit
        assert result.estimate.responses[source][0, 0] == -1e-300
        assert result.propagated_uncertainty == (1e-300 * unit if known else None)


def test_inverse_weight_underflow():
    with pytest.raises(ValueError, match="Weight underflow"):
        inverse_variance_mean(Quantity([1, 1]), [1, 1e200])


@pytest.mark.parametrize(
    "mean", [equal_weight_mean, inverse_variance_mean, covariance_mean]
)
def test_output_range(mean):
    def fit(values):
        if mean is inverse_variance_mean:
            return mean(values, [1, 1])
        return mean(values)

    tiny = np.finfo(float).smallest_subnormal.item()
    largest = np.finfo(float).max.item()
    basis = Source("basis", True)
    for size in (tiny, largest):
        result = fit(
            Quantity.from_responses([size, size] * u.m, {basis: [[-size], [-size]]})
        )
        assert result.estimate.nominal == size * u.m
        assert result.propagated_uncertainty == size * u.m
        assert result.estimate.responses[basis][0, 0] == -size
    with pytest.raises(ValueError, match="Estimate underflow"):
        fit(Quantity([0, tiny] * u.m, uncertainty=[1, 1]))
    with pytest.raises(ValueError, match="External uncertainty underflow"):
        fit(Quantity([tiny, 2 * tiny] * u.m, uncertainty=[1, 1]))
    with pytest.raises(ValueError, match="Response underflow"):
        fit(Quantity.from_responses([0, 0] * u.m, {basis: [[tiny, 0], [0, tiny]]}))
    with pytest.raises(ValueError, match="Propagated uncertainty overflow"):
        fit(Quantity.from_responses([0, 0] * u.m, {basis: [[largest, largest]] * 2}))


def test_many_subnormal_responses():
    # Each direction contributes (3/5)^2 quanta squared. The exact norm
    # is six quanta, but the stored row would have norm ten.
    t = 2.0**-1074
    source = Source("x", True)
    values = Quantity.from_responses(
        [1] * 5 * u.m, {source: [[t] * 100] * 3 + [[0] * 100] * 2}
    )
    with pytest.raises(ValueError, match="basis cannot preserve"):
        equal_weight_mean(values)


@pytest.mark.parametrize(
    "mean", [equal_weight_mean, inverse_variance_mean, covariance_mean]
)
@pytest.mark.parametrize("quanta", [2, 3, 5])
@pytest.mark.parametrize("scale, unit", [(2.0**-1074, u.m), (1, u.m), (1000, u.mm)])
def test_signed_basis_norm(mean, quanta, scale, unit):
    # Two disjoint blocks of 50 columns give equal row variances.
    # Each gain is 1/2 and the norm is exactly 5 times the input scale
    # times quanta. Odd subnormal counts round to different even counts.
    sources = [Source("positive", True), Source("negative", True)]
    block = [quanta * scale] * 50
    zero = [0] * 50
    values = Quantity.from_responses(
        [1, 1] * unit,
        {sources[0]: [block, zero], sources[1]: [zero, [-v for v in block]]},
    )
    args = ([1, 1],) if mean is inverse_variance_mean else ()
    if scale == 2.0**-1074 and quanta % 2:
        with pytest.raises(ValueError, match="basis cannot preserve"):
            mean(values, *args)
        return
    result = mean(values, *args)
    assert result.weights == (0.5, 0.5)
    assert result.estimate.nominal == 1 * unit
    assert result.degrees_of_freedom == 1
    assert result.external_uncertainty == 0 * unit
    assert result.propagated_uncertainty.m_as(unit) == 5 * quanta * scale
    for sign, source in zip((1, -1), sources, strict=True):
        assert result.estimate.responses[source].toarray().tolist() == [
            [sign * quanta * scale / 2] * 50
        ]


@pytest.mark.parametrize("sign", [-1, 1])
def test_subnormal_unknown_effects(sign):
    t = 2.0**-1074
    unknown = Source("offset", False)
    common = Source("reference", True)
    values = Quantity.from_responses(
        [0, 2] * u.m,
        {unknown: [[t] * 100, [sign * t] * 100], common: [[-t]] * 2},
    )
    for result in (equal_weight_mean(values), inverse_variance_mean(values, [1, 1])):
        assert result.weights == (0.5, 0.5)
        assert result.estimate.nominal == 1 * u.m
        assert result.degrees_of_freedom == 1
        assert result.external_uncertainty == 1 * u.m
        assert result.estimate.responses[common][0, 0] == -t
        assert result.estimate.uncertainty.missing == (("offset",) if sign == 1 else ())
        assert result.propagated_uncertainty == (None if sign == 1 else t * u.m)
    with pytest.raises(ValueError, match="Unknown covariance"):
        covariance_mean(values)


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize(
    "kind",
    ["integer", "mixed", "signed", "unsigned", "extended", "equal", "next_float"],
)
def test_adjacent_scales(kind, order, known):
    # A binary64 step at this magnitude is two metres.
    a = 2**53
    b = a + {"equal": 0, "next_float": 2}.get(kind, 1)
    scales = [a, b]
    if kind == "mixed":
        scales = [float(a), b]
    elif kind == "signed":
        scales = np.array(scales, dtype=np.int64)
    elif kind == "unsigned":
        scales = np.array(scales, dtype=np.uint64)
    elif kind == "extended":
        scales = np.array(scales, dtype=np.longdouble)
        b = int(scales[1])
    elif kind == "next_float":
        scales = [float(a), float(b)]

    source = Source("offset", known)
    values = Quantity.from_responses([a, -a] * u.m, {source: [[a], [-a]]})
    result = inverse_variance_mean(values, scales[::order])
    denominator = a * a + b * b
    expected = order * a * (b * b - a * a) / denominator
    assert result.weights == (b * b / denominator, a * a / denominator)[::order]
    assert result.estimate.nominal == expected * u.m
    assert result.estimate.responses[source][0, 0] == expected
    assert result.degrees_of_freedom == 1
    assert result.external_uncertainty == (2 * a * a * b / denominator) * u.m
    missing = not known and a != b
    assert result.estimate.uncertainty.missing == (("offset",) if missing else ())
    if missing:
        assert result.propagated_uncertainty is None
    else:
        assert result.propagated_uncertainty == abs(expected) * u.m


@pytest.mark.parametrize(
    "scales",
    [
        [True, 2],
        [1, 2j],
        [1, np.timedelta64(2, "D")],
        [1, 2 * u.m],
        np.array([1, 2], dtype=object),
        np.ma.array([1, 2], mask=[False, True]),
        [[1, 2]],
    ],
)
def test_reject_invalid_scale_types_and_shapes(scales):
    with pytest.raises((TypeError, ValueError)):
        inverse_variance_mean(Quantity([1, 2]), scales)


@pytest.mark.parametrize("container", [deque, UserList, list, tuple, range])
@pytest.mark.parametrize("a", [2**53, 2**63])
def test_sequence_preserves_adjacent_scales(container, a):
    lo = a if a == 2**53 else a - 1
    hi = lo + 1
    scales = (
        container(lo, hi + 1)
        if container is range
        else container([float(lo) if lo == 2**53 else lo, hi])
    )
    source = Source("missing", False)
    values = Quantity.from_responses([a, -a] * u.m, {source: [[a], [-a]]})
    result = inverse_variance_mean(values, scales)
    expected = a * (hi - lo) * (hi + lo) / (hi**2 + lo**2)
    assert result.estimate.nominal == expected * u.m
    assert result.estimate.responses[source][0, 0] == expected
    assert result.estimate.uncertainty.missing == ("missing",)
    assert result.propagated_uncertainty is None


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(False),
        np.ma.masked,
        1 * u.m,
        [1],
        None,
        np.inf,
        np.nan,
        0,
        -1,
        1j,
    ],
)
def test_invalid_sequence_element(bad):
    with pytest.raises((TypeError, ValueError)):
        inverse_variance_mean(Quantity([1, 2]), deque([1, bad]))


@pytest.mark.parametrize("scales", [{1, 2}, {1: 2, 2: 1}, b"12", iter([1, 2])])
def test_ambiguous_scales(scales):
    with pytest.raises(TypeError):
        inverse_variance_mean(Quantity([1, 2]), scales)


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_partial_budget_preserves_source_norm(known, sign):
    t = 2.0**-1074
    source, other = Source("x", known), Source("missing", False)
    rows = [[sign * t] * 25] * 3 + [[0] * 25] * 2
    values = Quantity.from_responses([1] * 5 * u.m, {source: rows, other: [[1]] * 5})
    # Each component rounds from 3/5 to one quantum, changing 3 to 5.
    with pytest.raises(ValueError, match="basis cannot preserve"):
        equal_weight_mean(values)
    result = equal_weight_mean(values.to(u.mm))
    assert result.estimate.responses[source].toarray().tolist() == [
        [sign * 600 * t] * 25
    ]
    assert result.propagated_uncertainty is None
    assert "missing" in result.estimate.uncertainty.missing


def test_combined_known_norm_with_missing_source():
    # Each single length rounds to t. Together sqrt(3)*0.6 rounds to one
    # quantum but sqrt(3) rounds to two.
    t = 2.0**-1074
    rows = {Source(str(i), True): [[t]] * 3 + [[0]] * 2 for i in range(3)}
    rows[Source("unknown", False)] = [[1]] * 5
    with pytest.raises(ValueError, match="basis cannot preserve"):
        equal_weight_mean(Quantity.from_responses([1] * 5 * u.m, rows))


def test_missing_source_cancels_before_rounding():
    source = Source("missing", False)
    t = 2.0**-1074
    values = Quantity.from_responses([1, 1] * u.m, {source: [[t] * 25, [-t] * 25]})
    result = equal_weight_mean(values)
    assert result.estimate.uncertainty.missing == ()
    assert result.propagated_uncertainty == 0 * u.m
