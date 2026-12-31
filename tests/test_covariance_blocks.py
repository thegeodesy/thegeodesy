"""Synthetic covariance blocks in ordered velocity and acceleration units."""

from fractions import Fraction
from itertools import permutations

import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.analysis import (
    covariance_factors,
    cross_covariance,
    propagate_responses,
)
from thegeodesy.metrology import Quantity, QuantityState, Source, SourceRegistry

V, A = u.m / u.s, u.m / u.s**2
EPS = np.finfo(float).eps
# Allow 32 binary64 rounding units for scaling, a two-dimensional
# eigensolve and a short product. Use absolute input scales at cancellation.
TOL = 32 * EPS


def _block(cross, scale=1.0):
    return [
        [4 * scale * V**2, cross * scale * V * A],
        [cross * scale * V * A, 9 * scale * A**2],
    ]


def test_signed_responses_and_cross_covariance():
    # Both components are positive along the same axis. Multiply a by
    # two elapsed SI seconds to put it in m/s. For x = v + 2a, y = 3v - 2a
    # the covariance is 3*4 + (6-2)*cross - 4*9 in m²/s².
    cases = [(3, -12), (-3, -36), (6, 0), (-6, -48)]
    blocks = [_block(cross) for cross, _ in cases]
    blocks.append(_block(0, 0))

    factors = covariance_factors(blocks, units=(V, A))

    assert factors.shape == (5, 2, 2)
    assert factors.dtype == np.float64
    assert np.isfinite(factors).all()
    assert_array_equal(factors[-1], np.zeros((2, 2)))
    for factor, (cross, expected) in zip(factors[:-1], cases, strict=True):
        # The correlation root has diagonal d and off-diagonal h.
        # Its sum and difference along (1, ±1) are sqrt(1 ± cross/6).
        if abs(cross) == 3:
            d = (np.sqrt(6) + np.sqrt(2)) / 4
            h = np.sign(cross) * (np.sqrt(6) - np.sqrt(2)) / 4
        else:
            d = 1 / np.sqrt(2)
            h = np.sign(cross) * d
        assert_allclose(factor, [[2 * d, 2 * h], [3 * h, 3 * d]], rtol=TOL, atol=0)
        assert_allclose(factor @ factor.T, [[4, cross], [cross, 9]], rtol=TOL, atol=0)

        scaled = {"pair": factor * [[1], [2]]}
        x = propagate_responses(1, ([[1, 1]], scaled))
        y = propagate_responses(1, ([[3, -1]], scaled))
        assert_allclose(
            x["pair"].toarray(),
            [[2 * d + 6 * h, 2 * h + 6 * d]],
            atol=8 * TOL,
            rtol=0,
        )
        assert_allclose(
            y["pair"].toarray(),
            [[6 * (d - h), 6 * (h - d)]],
            atol=12 * TOL,
            rtol=0,
        )
        actual = cross_covariance(x, y, shape=(1, 1))
        assert_allclose(actual, [[expected]], atol=96 * TOL, rtol=0)


def test_fresh_factor_leaves_independently_saved_basis_intact():
    # The stored rank-one response uses the negative second column only.
    source = Source("pair", known=True)
    velocity = Quantity.from_responses(0 * V, {source: [[0, -2]]})
    acceleration = Quantity.from_responses(0 * A, {source: [[0, -3]]})
    first = QuantityState.capture(velocity)
    second = QuantityState.capture(acceleration)

    (fresh,) = covariance_factors([_block(6)], units=(V, A))
    registry = SourceRegistry()
    a = second.restore(registry)
    v = first.restore(registry)

    assert fresh.shape == (2, 2)
    for original, restored, response in [(velocity, v, -2), (acceleration, a, -3)]:
        assert_array_equal(original.responses[source].toarray(), [[0, response]])
        assert_array_equal(restored.responses[source].toarray(), [[0, response]])
    assert v.covariance(a).m_as(V * A).item() == 6


def test_equivalent_products_and_reordered_axes():
    # Use different product units on opposite sides of the diagonal.
    block = [
        [40000 * (u.cm / u.s) ** 2, -300 * u.cm / u.s * A],
        [-3000 * V * u.mm / u.s**2, 9 * A**2],
    ]
    (reference,) = covariance_factors([_block(-3)], units=(V, A))

    (actual,) = covariance_factors([block], units=(u.cm / u.s, A))
    reversed_block = [row[::-1] for row in block[::-1]]
    (reverse,) = covariance_factors([reversed_block], units=(A, V))

    assert_allclose(actual, reference * [[100], [1]], rtol=TOL, atol=0)
    assert_allclose(reverse, reference[::-1, ::-1], rtol=TOL, atol=0)
    assert block[0][1].magnitude == -300


def test_three_columns_with_an_exact_middle_quantity():
    block = np.array([[4, 0, -3], [0, 0, 0], [-3, 0, 9]]) * u.mm**2

    (factor,) = covariance_factors([block], units=[u.mm] * 3)

    assert factor.shape == (3, 3)
    assert_array_equal(factor[:, 1], 0)
    assert_array_equal(factor[1], 0)
    assert_allclose(factor @ factor.T, block.magnitude, rtol=TOL, atol=0)


def test_independent_scales_and_roundoff():
    # At correlation 1 + 4 eps the negative mode is within 16 eps.
    # Squaring the clipped root gives all ones to that tolerance.
    scales = [1e300, 1e-300, 1.0]
    blocks = [_block(6 * (1 + 4 * EPS), scale) for scale in scales]

    factors = covariance_factors(blocks, units=(V, A))

    for block, scale, factor in zip(blocks, scales, factors, strict=True):
        (alone,) = covariance_factors([block], units=(V, A))
        assert_array_equal(factor, alone)
        normalised = factor / np.sqrt(scale)
        assert_allclose(normalised @ normalised.T, [[4, 6], [6, 9]], atol=0, rtol=TOL)


def test_unequal_variances_within_one_block():
    block = [[1e300 * V**2, -0.5 * V * A], [-0.5 * V * A, 1e-300 * A**2]]
    (factor,) = covariance_factors([block], units=(V, A))

    normalised = factor / [[1e150], [1e-150]]
    assert_allclose(normalised @ normalised.T, [[1, -0.5], [-0.5, 1]], rtol=TOL, atol=0)
    block[0][1] = block[1][0] = 2 * V * A
    with pytest.raises(ValueError, match="block 0"):
        covariance_factors([block], units=(V, A))


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
@pytest.mark.parametrize(
    "failure",
    ["unit", "nonfinite", "negative", "asymmetric", "indefinite", "roundoff", "zero"],
)
def test_invalid_block_with_and_without_neighbours(scale, failure):
    block = _block(3, scale)
    if failure == "unit":
        block[1][0] = 3 * scale * V**2
    elif failure == "nonfinite":
        block[0][1] = np.inf * V * A
    elif failure == "negative":
        block[1][1] = -EPS * scale * A**2
    elif failure == "asymmetric":
        block[0][1] *= -1
    elif failure == "indefinite":
        block = _block(7, scale)
    elif failure == "roundoff":
        block = _block(6 * (1 + 64 * EPS), scale)
    else:
        block[0][0] = 0 * V**2

    for prefix in ([], [_block(-3, 1e300), _block(3, 1e-300)]):
        with pytest.raises(ValueError, match=f"block {len(prefix)}"):
            covariance_factors([*prefix, block], units=(V, A))


@pytest.mark.parametrize(
    "entry",
    [
        3,
        3j * V * A,
        np.nan * V * A,
        [3] * V * A,
        u.Quantity(np.ma.array(3, mask=True), V * A),
        3 * u.rad * V * A,
    ],
)
def test_invalid_entry_in_second_block(entry):
    bad = _block(3)
    bad[0][1] = entry
    with pytest.raises((ValueError, TypeError), match="block 1"):
        covariance_factors([_block(3), bad], units=(V, A))


@pytest.mark.parametrize("block", [[], [[], []], [[1], [2, 3]], np.eye(3) * u.m**2])
def test_invalid_block_shape(block):
    with pytest.raises(ValueError, match="block 1"):
        covariance_factors([_block(3), block], units=(V, A))


@pytest.mark.parametrize("units", [(), {V, A}, ("m/s", A), (1 * V, A), (u.degC, A)])
def test_require_ordered_linear_units(units):
    with pytest.raises((ValueError, TypeError)):
        covariance_factors([_block(3)], units=units)


def test_empty_batch():
    with pytest.raises(ValueError, match="empty"):
        covariance_factors([], units=(V, A))


@pytest.mark.parametrize("cross", [-1e-20, 1e-20])
def test_weak_correlation_retains_sign(cross):
    # The eigenvalues 1 ± r both round to 1. In the principal root the
    # off-diagonal r/2 + O(r³) is still representable in both rows.
    (factor,) = covariance_factors([_block(cross)], units=(V, A))

    assert_allclose(factor[0, 1], cross / 6, rtol=TOL, atol=0)
    assert_allclose(factor[1, 0], cross / 4, rtol=TOL, atol=0)
    assert_allclose(factor[0] @ factor[1], cross, rtol=TOL, atol=0)


def test_zero_variance_column_with_multiple_null_directions():
    signed = np.array([5.0, -2.0, 0.0, 3.0, -10.0])
    block = np.outer(signed, signed) * u.m**2
    (factor,) = covariance_factors([block], units=[u.m] * 5)

    assert_array_equal(factor[:, 2], 0)
    assert_array_equal(factor[2], 0)
    assert_allclose(factor @ factor.T, block.magnitude, rtol=TOL, atol=0)


def test_promote_before_conversion_and_keep_single_column():
    block = u.Quantity(np.array([[4]], dtype=np.float16), u.mm**2)
    factors = covariance_factors([block], units=(u.m,))

    assert factors.shape == (1, 1, 1)
    assert_allclose(factors, [[[0.002]]], rtol=TOL, atol=0)


@pytest.mark.parametrize(
    "entry", [np.nextafter(0.0, 1.0) * u.mm**2, np.finfo(float).max * u.km**2]
)
def test_unrepresentable_conversion_identifies_block(entry):
    with pytest.raises(ValueError, match="block 1"):
        covariance_factors([[[1 * u.m**2]], [[entry]]], units=(u.m,))


@pytest.mark.parametrize("n", [2, 5, 8])
def test_exact_rank_one_keeps_all_columns_in_one_direction(n):
    # For R = s sᵀ with signs s, R² = n R, so sqrt(R) = R / sqrt(n).
    signed = np.arange(2.0, n + 2.0)
    signed[::2] *= -1
    block = np.outer(signed, signed) * u.m**2
    (factor,) = covariance_factors([block], units=[u.m] * n)

    assert factor.shape == (n, n)
    assert np.linalg.matrix_rank(factor) == 1
    expected = np.outer(signed, np.sign(signed)) / np.sqrt(n)
    assert_allclose(factor, expected, rtol=TOL, atol=0)


def test_close_to_perfect_correlation_retains_positive_mode():
    # A strictly positive 8 eps eigenvalue lies below the allowance for
    # negative roundoff. It still contributes to the signed difference.
    r = 1 - 8 * EPS
    block = [[1, r], [r, 1]] * u.m**2
    (factor,) = covariance_factors([block], units=(u.m, u.m))

    assert_allclose(
        factor[0] - factor[1], np.sqrt(8 * EPS) * np.array([1, -1]), rtol=0, atol=TOL
    )


@pytest.mark.skipif(
    np.finfo(np.longdouble).smallest_subnormal >= np.finfo(float).smallest_subnormal,
    reason="Requires a wider exponent range than binary64",
)
def test_convert_wide_magnitudes_before_rounding_to_float64():
    # Both eigenvalues are representable in m². Rounding in Tm² first
    # would turn the ±0.25 w mode into a zero in both cases.
    w = np.ldexp(np.longdouble(1), -1074)
    invalid = w * np.array([[0.75, 1], [1, 0.75]], dtype=np.longdouble)
    block = u.Quantity(invalid, u.Tm**2)
    velocity, acceleration = u.Tm / u.s, u.Tm / u.s**2
    mixed = [
        [invalid[0, 0] * velocity**2, w * velocity * acceleration],
        [w * velocity * acceleration, invalid[1, 1] * acceleration**2],
    ]

    for bad in (block, block.to(u.m**2)):
        with pytest.raises(ValueError, match=r"block 0.*positive semidefinite"):
            covariance_factors([bad], units=(u.m, u.m))
    with pytest.raises(ValueError, match=r"block 0.*positive semidefinite"):
        covariance_factors([mixed], units=(V, A))

    valid = u.Quantity(invalid[:, ::-1], u.Tm**2)
    factors = covariance_factors([valid, valid.to(u.m**2)], units=(u.m, u.m))
    assert_array_equal(factors[0], factors[1])
    # The difference direction has standard deviation sqrt(w * 10²⁴) / 2.
    difference = factors[0, 0] - factors[0, 1]
    expected = 2.0**-538 * 1e12
    assert_allclose(difference, [expected, -expected], rtol=TOL, atol=0)


def test_weak_coupling_to_a_correlated_pair_in_every_order():
    covariance = np.array([[2.0**120, 1, -1 / 32], [1, 1, 0.5], [-1 / 32, 0.5, 1]])
    # In sum and difference coordinates the pair has roots p and q.
    # Squaring the full root multiplies the weak couplings by 1+p and
    # 1+q respectively. The omitted relative terms are O(2**-120).
    p, q = np.sqrt(1.5), np.sqrt(0.5)
    plus, minus = (1 - 1 / 32) / (1 + p), (1 + 1 / 32) / (1 + q)
    x, y = (plus + minus) / 2, (plus - minus) / 2
    d, h = (p + q) / 2, (p - q) / 2
    scale = 2.0**60
    expected = [[scale, x, y], [x / scale, d, h], [y / scale, h, d]]

    for order in permutations(range(3)):
        block = covariance[np.ix_(order, order)] * u.m**2
        (permuted,) = covariance_factors([block], units=(u.m,) * 3)
        undo = np.argsort(order)
        factor = permuted[np.ix_(undo, undo)]
        cross = cross_covariance(
            {"shared": factor[:1]}, {"shared": factor[1:]}, shape=(1, 2)
        )

        assert_allclose(factor, expected, rtol=TOL, atol=0)
        assert_allclose(factor @ factor.T, covariance, rtol=TOL, atol=0)
        assert_allclose(cross, [[1, -1 / 32]], rtol=TOL, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_scale_responses_before_halving_subnormal_correlations(sign):
    # With r = ±2**-1074, r/2 underflows. The cubic term is negligible
    # and both row-scaled responses round to exact powers of two.
    variance, cross = 2.0**1022, sign * 2.0**-52
    block = [[variance * V**2, cross * V * A], [cross * V * A, variance * A**2]]

    (factor,) = covariance_factors([block], units=(V, A))

    weak = sign * 2.0**-564
    assert_array_equal(factor, [[2.0**511, weak], [weak, 2.0**511]])
    assert_array_equal(factor @ factor.T, [[variance, cross], [cross, variance]])


def test_scalar_integer_beyond_uint64_has_the_same_factor_as_float():
    for variance in (2**64, float(2**64)):
        factors = covariance_factors([[[variance * u.m**2]]], units=(u.m,))
        assert_array_equal(factors, [[[2.0**32]]])


def test_foreign_quantity_matrix_identifies_registry_and_block():
    other = pint.UnitRegistry()
    valid = np.eye(2) * u.m**2
    foreign = np.eye(2) * other.m**2

    with pytest.raises(TypeError, match=r"block 1.*shared registry"):
        covariance_factors([valid, foreign], units=(u.m, u.m))


def test_subnormal_product_conversion_preserves_correlation():
    q = 2.0**-997
    tera = (u.Tm / u.s, u.Tm / u.s**2)

    def block(d, c, e):
        return [[d * q * V**2, c * q * V * A], [c * q * V * A, e * q * A**2]]

    for units in (tera, (V, A)):
        with pytest.raises(ValueError, match="block 0"):
            covariance_factors([block(4, 5, 4)], units=units)

    # Compare in units of sqrt(q) m/s and sqrt(q) m/s² before squaring.
    factors = covariance_factors([block(5, 4, 5), block(8, 12, 18)], units=tera)
    positive, singular = factors / (np.sqrt(q) * 1e-12)
    assert_allclose(positive, [[2, 1], [1, 2]], rtol=TOL, atol=0)
    assert_allclose(positive @ positive.T, [[5, 4], [4, 5]], rtol=TOL, atol=0)
    assert_allclose(singular, [[2, 2], [3, 3]], rtol=TOL, atol=0)


def test_weak_coupling_between_correlated_pairs_in_every_order():
    pair = np.array([[1.0, 0.5], [0.5, 1.0]])
    identity = np.eye(2)
    covariance = np.block([[2.0**120 * pair, identity], [identity, pair]])
    # In sum and difference coordinates the two pairs split into modes
    # with eigenvalues lambda ± t. Rationalise the root difference.
    t = 2.0**-60
    modes = np.array([1.5, 0.5])
    plus, minus = 1 / (np.sqrt(modes + t) + np.sqrt(modes - t))
    same, opposite = (plus + minus) / 2, (plus - minus) / 2
    expected = [[same, opposite], [opposite, same]]
    for order in permutations(range(4)):
        block = covariance[np.ix_(order, order)] * u.m**2
        (factor,) = covariance_factors([block], units=(u.m,) * 4)
        undo = np.argsort(order)
        factor = factor[np.ix_(undo, undo)]
        # Absolute roundoff on the 1 m and 1 m² cross scales.
        assert_allclose(factor[:2, 2:], expected, rtol=0, atol=TOL)
        assert_allclose((factor @ factor.T)[:2, 2:], identity, rtol=0, atol=TOL)


def test_real_fraction_variance():
    for x in (2.25, Fraction(9, 4)):
        factors = covariance_factors([[[u.Quantity(x, u.m**2)]]], units=(u.m,))
        assert_array_equal(factors, [[[1.5]]])


@pytest.mark.parametrize("shape", [(), (2,), (3,), (2, 1), (2, 2, 1)])
def test_quantity_shape_error_identifies_block(shape):
    blocks = [np.eye(2) * u.m**2, np.ones(shape) * u.m**2]
    with pytest.raises(ValueError, match="block 1"):
        covariance_factors(blocks, units=(u.m, u.m))


@pytest.mark.parametrize("r", [0.5, -0.98, 0.98, 1 - 2**-40])
@pytest.mark.parametrize(("power", "padding"), [(60, None), (60, 0), (100, 4)])
def test_coupled_modes_with_independent_padding(r, power, padding):
    # Positive length axes in metres. The two pair modes decouple into
    # 2 by 2 correlations with diagonal lambda and signed link t.
    pair = np.array([[1.0, r], [r, 1.0]])
    scale = 2.0**power
    modes = np.array([1 + r, 1 - r])
    for sign in (-1, 1):
        link = sign * np.eye(2)
        covariance = np.block([[scale**2 * pair, link], [link, pair]])
        if padding is not None:
            covariance = np.pad(covariance, (0, 1))
            covariance[-1, -1] = padding
        t = sign / scale
        plus, minus = sign / (np.sqrt(modes + t) + np.sqrt(modes - t))
        same, opposite = (plus + minus) / 2, (plus - minus) / 2
        expected = np.array([[same, opposite], [opposite, same]])
        n = len(covariance)
        for order in (np.arange(n), np.roll(np.arange(n)[::-1], 2)):
            block = covariance[np.ix_(order, order)] * u.m**2
            (factor,) = covariance_factors([block], units=(u.m,) * n)
            undo = np.argsort(order)
            factor = factor[np.ix_(undo, undo)]
            assert_allclose(factor[:2, 2:4], expected, rtol=TOL, atol=0)
            assert_allclose(factor[2:4, :2], expected / scale, rtol=TOL, atol=0)
            # Bound cancellation near a null by the sum of absolute
            # products for each entry in m², independent of large variances.
            left, right = factor[:2], factor[2:4]
            error = abs(left @ right.T - link)
            assert np.all(error <= TOL * (abs(left) @ abs(right).T))
            if padding is not None:
                assert_array_equal(factor[-1], [0, 0, 0, 0, np.sqrt(padding)])
                assert_array_equal(factor[:, -1], factor[-1])


@pytest.mark.parametrize("sign", [-1, 1])
def test_weakly_coupled_singular_groups(sign):
    # Each group has only its sum mode. The corresponding correlation
    # eigenvalues are 2 ± 2/scale, with two exact difference nulls.
    scale = 2.0**80
    pair = np.ones((2, 2))
    link = sign * pair
    covariance = np.block([[scale**2 * pair, link], [link, pair]])
    # The omitted relative term is O(scale**-2), below float64 resolution.
    expected = np.block(
        [[scale * pair, link / 2], [link / (2 * scale), pair]]
    ) / np.sqrt(2)
    for order in permutations(range(4)):
        block = covariance[np.ix_(order, order)] * u.m**2
        (factor,) = covariance_factors([block], units=(u.m,) * 4)
        undo = np.argsort(order)
        factor = factor[np.ix_(undo, undo)]
        assert_allclose(factor, expected, rtol=TOL, atol=0)
        assert_allclose(factor @ factor.T, covariance, rtol=TOL, atol=0)


def test_padded_pair_at_binary64_correlation_limit():
    # Even when longdouble is binary64, the physical responses are normal.
    variance = 2.0**1022
    cross = -(2.0**-52)
    pair = np.array([[variance, cross], [cross, variance]])
    assert abs(cross) / variance == np.finfo(float).smallest_subnormal
    block = np.pad(pair, (0, 1)) * u.m**2
    (factor,) = covariance_factors([block], units=(u.m,) * 3)
    assert_array_equal(factor[0], [2.0**511, -(2.0**-564), 0])
    assert_array_equal(factor @ factor.T, np.pad(pair, (0, 1)))


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("steps", [1, 3, 9])
@pytest.mark.parametrize("power", [-900, 0, 900])
def test_small_positive_determinant(sign, steps, power):
    # In units of 2**power m² the signed difference has variance
    # (steps - 1/2) eps. Expand the determinant before subtracting 1.
    variance = (steps - 0.5) * EPS
    determinant = variance - steps * EPS**2 / 2
    pair = np.array([[1 + steps * EPS, sign], [sign, 1 - EPS / 2]])
    for order in ([0, 1], [1, 0], [2, 0]):
        block = np.zeros((max(order) + 1,) * 2)
        active = np.ix_(order, order)
        block[active] = np.ldexp(pair, power)
        (factor,) = covariance_factors([block * u.m**2], units=(u.m,) * len(block))
        response = np.ldexp(factor[active], -power // 2)
        # Cancellation of order-one responses costs absolute rounding units.
        difference = response[0] - sign * response[1]
        assert_allclose(np.linalg.norm(difference), np.sqrt(variance), atol=TOL, rtol=0)
        assert_allclose(np.linalg.det(response), np.sqrt(determinant), atol=TOL, rtol=0)
        assert_allclose(response @ response.T, pair, atol=0, rtol=TOL)


@pytest.mark.parametrize("sign", [-1, 1])
def test_converted_rank_one_with_padding(sign):
    direction = np.array([2.0, 0.0, sign * 3.0])
    block = np.outer(direction, direction) * u.m**2
    (factor,) = covariance_factors([block], units=(u.cm,) * 3)
    expected = 100 * np.outer(direction, np.sign(direction)) / np.sqrt(2)
    assert_allclose(factor, expected, rtol=TOL, atol=0)
    assert_array_equal(factor[:, 0], sign * factor[:, 2])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("step", [0, 1])
def test_difference_in_centimetres_after_row_conversion(sign, step):
    # The signed difference has variance step * eps / 2 cm² exactly.
    e = step * EPS
    pair = np.array([[1 + e, sign], [sign, 1 - e / 2]])
    array = pair * u.cm**2
    nested = [[x * u.cm**2 for x in row] for row in pair]
    for units, scales in [((u.m, u.cm), [100, 1]), ((u.cm, u.m), [1, 100])]:
        factors = covariance_factors([array, nested, array], units=units)
        assert_array_equal(factors[0], factors[1])
        assert_array_equal(factors[0], factors[2])
        response = factors[0] * np.array(scales)[:, None]
        difference = response[0] - sign * response[1]
        assert_allclose(np.linalg.norm(difference), np.sqrt(e / 2), atol=TOL, rtol=0)
        assert np.linalg.matrix_rank(response) == 1 + step
        if not step:
            assert_array_equal(response[:, 0], sign * response[:, 1])
            assert_allclose(response, pair / np.sqrt(2), rtol=TOL, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_mixed_product_null_after_one_second(sign):
    # Both standard deviations are 1 cm/s after one SI second.
    block = [
        [(u.cm / u.s) ** 2 * 1, sign * 100 * u.mm**2 / u.s**3],
        [sign * 100000000 * u.um**2 / u.s**3, 100 * (u.mm / u.s**2) ** 2],
    ]
    for order in ([0, 1], [1, 0]):
        units = (V, u.nm / u.s**2)
        entries = [[block[i][j] for j in order] for i in order]
        (factor,) = covariance_factors([entries], units=[units[i] for i in order])
        common = factor[np.ix_(order, order)] * [[100], [1e-7]]
        assert_allclose(common[0] - sign * common[1], 0, atol=TOL, rtol=0)
        assert_array_equal(common[:, 0], sign * common[:, 1])


def test_singular_plane_in_mixed_length_units():
    # Three unit vectors 120 degrees apart sum to zero. The correlation
    # is 3/2 times the orthogonal projector onto the sum-zero plane.
    plane = 1.5 * np.eye(3) - 0.5
    block = np.pad(plane, (0, 1)) * u.cm**2
    (factor,) = covariance_factors([block], units=(u.m, u.cm, u.mm, u.km))
    common = factor * [[100], [1], [0.1], [1e5]]
    assert_allclose(common.sum(axis=0), 0, atol=TOL, rtol=0)
    assert_allclose(common, block.magnitude / np.sqrt(1.5), atol=0, rtol=TOL)
    assert np.linalg.matrix_rank(common) == 2


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    ("named", "expanded"),
    [
        (u.kph, u.km / u.hour),
        (u.mph, u.mile / u.hour),
        (u.kph / u.s, u.km / u.hour / u.s),
        (u.psi, u.lbf / u.inch**2),
        (u.hPa, u.hectonewton / u.m**2),
        (u.Gal, u.cm / u.s**2),
        (u.mGal, u.Gal / u.km * u.m),
        (u.rpm, u.turn / u.minute),
        (u.arcsec / u.hour, u.arcsecond / u.h),
        (u.inch, u.international_inch),
        (u.kayser, u.cm**-1),
        (u.gpu, u.m**2 / u.s**2 * u.km / u.hectometer),
        (u.kph**-1, u.hour / u.km),
        (u.kph**0.5, (u.km / u.hour) ** 0.5),
    ],
)
def test_equivalent_definitions_preserve_signed_modes(named, expanded, sign):
    # After one second the two rows agree up to sign. A one-ulp
    # reduction in correlation instead gives a real difference of sqrt(eps).
    rate = named / u.s
    reference = np.array([[1, sign], [sign, 1]]) / np.sqrt(2)
    for lower in (named, expanded):
        block = [
            [1 * named**2, sign * expanded * rate],
            [sign * lower * rate, 1 * rate**2],
        ]
        for output in (named, expanded):
            (factor,) = covariance_factors([block], units=(output, rate))
            assert_allclose(factor, reference, rtol=TOL)
            assert np.linalg.matrix_rank(factor) == 1
            assert np.linalg.norm(factor[0] - sign * factor[1]) <= 1e-13
        block[0][1] = block[0][1] * (1 - EPS / 2)
        block[1][0] = block[1][0] * (1 - EPS / 2)
        (factor,) = covariance_factors([block], units=(named, rate))
        assert_allclose(
            np.linalg.norm(factor[0] - sign * factor[1]), np.sqrt(EPS), atol=TOL, rtol=0
        )

    (factor,) = covariance_factors(
        [np.array([[1, sign], [sign, 1]]) * expanded**2], units=(named, named)
    )
    assert_allclose(factor, reference, rtol=TOL)


def test_nondecimal_definition_ratios():
    # One foot is exactly twelve inches and one degree is 3600 arcseconds.
    for large, small, ratio in [(u.ft, u.inch, 12), (u.degree, u.arcsec, 3600)]:
        block = [
            [1 * large**2, ratio * small * large],
            [1 * large**2, ratio**2 * small**2],
        ]
        (factor,) = covariance_factors([block], units=(large, large))
        assert_allclose(factor, np.full((2, 2), 1 / np.sqrt(2)), rtol=TOL)
