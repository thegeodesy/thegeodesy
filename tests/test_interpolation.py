"""Synthetic displacements in mm at exact epochs, with no timing errors.

Use exactly representable binary fractions or explicitly derived nearest
floats for the weights. Check the resulting integer and dyadic controls
exactly, as for knot indices, elapsed nanoseconds and coverage decisions.
"""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix

from thegeodesy import u
from thegeodesy.analysis import (
    MeasurementInterpolation,
    interpolate_measurements,
    verify_linear_map,
)
from thegeodesy.metrology import Quantity, QuantityState, Source
from thegeodesy.referencing import Epoch, Interval

ORIGIN = Epoch(2451545, scale="tai")
SECOND = 10**9
KNOTS = ORIGIN + Interval([0, 2 * SECOND, 4 * SECOND])
SAMPLES = [-2, 4, 12] * u.mm


def test_utc_leap_second_and_exact_knots():
    # IERS Bulletin C 52 (2016) gives three successive SI seconds.
    # https://hpiers.obspm.fr/iers/bul/bulc/bulletinc.52
    utc = Epoch.from_iso(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"],
        scale="utc",
    )
    knots = utc[::2]
    x = [-4, 8] * u.mm

    result = interpolate_measurements(knots, x, utc[1:2], max_gap=2 * u.s)

    assert isinstance(result, MeasurementInterpolation)
    assert_array_equal(result.left, [0])
    assert_array_equal(result.right, [1])
    assert_array_equal(result.right_fraction, [0.5])
    assert_array_equal(result.gap_ns, [2 * SECOND])
    assert_array_equal(result.values.nominal.m_as(u.mm), [2])
    assert result.values.responses == {}
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(knots, x, utc[1:2], max_gap=1 * u.s)

    endpoints = interpolate_measurements(
        knots, x, knots[::-1].to_scale("tt"), max_gap=1 * u.ns
    )
    assert_array_equal(endpoints.left, [1, 0])
    assert_array_equal(endpoints.right, endpoints.left)
    assert_array_equal(endpoints.right_fraction, [0, 0])
    assert_array_equal(endpoints.gap_ns, [0, 0])
    assert_array_equal(endpoints.matrix.toarray(), [[0, 1], [1, 0]])
    assert endpoints.matrix.nnz == 2


def test_signed_responses_and_shared_sample_covariance():
    # A negative middle response still gives three independent unit
    # variances. Each midpoint uses two half responses, sharing just one.
    noise = Source("samples", True)
    x = Quantity.from_responses(SAMPLES, {noise: np.diag([1, -1, 1])})
    target = ORIGIN + Interval([SECOND, 3 * SECOND])
    weights = np.array([[0.5, 0.5, 0], [0, 0.5, 0.5]])
    signed = [[0.5, -0.5, 0], [0, -0.5, 0.5]]
    expected = np.array([[0.5, 0.25], [0.25, 0.5]])  # mm²

    result = interpolate_measurements(KNOTS, x, target, max_gap=2000 * u.ms)
    y = result.values

    assert isinstance(result.matrix, csr_matrix)
    assert_array_equal(result.matrix.toarray(), weights)
    assert y.nominal.units == u.mm
    assert_array_equal(y.nominal.magnitude, [1, 8])
    assert_array_equal(y.responses[noise].toarray(), signed)
    assert_array_equal(y.covariance(y).m_as(u.mm**2), expected)
    assert_array_equal(y.covariance(x).m_as(u.mm**2), weights)

    # Subtract one common zero with standard uncertainty 2 mm. Its
    # response is -2 mm at both targets, adding 4 mm² to every entry.
    zero = Source("zero", True)
    offset = Quantity.from_responses(0 * u.mm, {zero: [[2]]})
    corrected = x - offset
    covariance = np.eye(3) + 4

    z = interpolate_measurements(KNOTS, corrected, target, max_gap=2 * u.s).values
    change = z[1] - z[0]

    assert tuple(z.responses) == (noise, zero)
    assert_array_equal(z.responses[noise].toarray(), signed)
    assert_array_equal(z.responses[zero].toarray(), [[-2], [-2]])
    assert_array_equal(z.covariance(z).m_as(u.mm**2), expected + 4)
    assert_array_equal(z.covariance(z).m_as(u.mm**2), weights @ covariance @ weights.T)
    assert change.responses[zero].nnz == 0
    assert change.covariance(change).m_as(u.mm**2) == 0.5
    verify_linear_map(result.matrix, corrected, z)


def test_permuted_and_repeated_targets_with_unknown_sources():
    x = Quantity(SAMPLES, name="unresolved")
    (source,) = x.responses
    target = ORIGIN + Interval([3_500_000_000, 500_000_000, 3_500_000_000, 2 * SECOND])
    expected = [[0, 0.25, 0.75], [0.75, 0.25, 0], [0, 0.25, 0.75], [0, 1, 0]]

    result = interpolate_measurements(KNOTS, x, target, max_gap=2 * u.s)
    y = result.values

    assert_array_equal(result.left, [1, 0, 1, 1])
    assert_array_equal(result.right, [2, 1, 2, 1])
    assert_array_equal(result.right_fraction, [0.75, 0.25, 0.75, 0])
    assert_array_equal(result.gap_ns, [2 * SECOND, 2 * SECOND, 2 * SECOND, 0])
    assert_array_equal(np.diff(result.matrix.indptr), [2, 2, 2, 1])
    assert_array_equal(result.matrix.toarray(), expected)
    assert_array_equal(y.nominal.m_as(u.mm), [10, -0.5, 10, 4])
    assert_array_equal(y.responses[source].toarray(), expected)
    assert y.uncertainty.missing == ("unresolved",)
    with pytest.raises(ValueError, match="unresolved"):
        y.covariance(y)
    assert (y[2] - y[0]).uncertainty.std.magnitude == 0
    assert (y[3] - x[1]).uncertainty.std.magnitude == 0


def test_nanosecond_offsets_after_decades():
    # At 2**60 ns (over 36 years), binary64 elapsed times would merge
    # all four nearby ticks. Only the short interval may be interpolated.
    span = 2**60
    knots = ORIGIN + Interval([0, span, span + 2, span + 3])
    target = ORIGIN + Interval([span, span + 1, span + 2, span + 3])
    x = [1, 6, 8, 12] * u.mm

    result = interpolate_measurements(knots, x, target, max_gap=2 * u.ns)

    assert result.gap_ns.dtype == np.int64
    assert_array_equal(result.gap_ns, [0, 2, 0, 0])
    assert_array_equal(result.left, [1, 1, 2, 3])
    assert_array_equal(result.right, [1, 2, 2, 3])
    assert_array_equal(result.values.nominal.magnitude, [6, 7, 8, 12])

    # One tick before the far knot the right fraction rounds to one,
    # but the left source still contributes 2**-60 of its response.
    near = ORIGIN + Interval([span - 1])
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(knots, x, near, max_gap=(span - 1) * u.ns)
    unknown = Source("initial", False)
    uncertain = Quantity.from_responses(x, {unknown: [[1], [0], [0], [0]]})
    edge = interpolate_measurements(knots, uncertain, near, max_gap=span * u.ns)
    assert_array_equal(edge.gap_ns, [span])
    assert edge.matrix[0, 0] == 2**-60
    assert edge.matrix.nnz == 2
    assert edge.values.responses[unknown][0, 0] == 2**-60
    assert edge.values.uncertainty.missing == ("initial",)


def test_common_response_across_a_long_interval():
    # The first target is 85 ns short of halfway, i.e. about 1.33 steps
    # below 0.5 and 0.66 steps above 0.5 for the complementary weight.
    # Rounding the tick counts separately would spoil unit gain.
    span = 2**60 + 170
    knots = ORIGIN + Interval([0, span])
    target = ORIGIN + Interval([2**59, span])
    common = Quantity(0 * u.mm, name="zero")
    x = Quantity.exact([1, 3] * u.mm) + common
    weights = [[np.nextafter(0.5, 1), np.nextafter(0.5, 0)], [0, 1]]

    result = interpolate_measurements(knots, x, target, max_gap=span * u.ns)

    assert_array_equal(result.matrix.toarray(), weights)
    assert (result.values[1] - result.values[0]).uncertainty.std.magnitude == 0


def test_shared_response_cancels_at_non_dyadic_fractions():
    # At 2/10 and 3/10 the independently rounded products of the two
    # weights with 3 mm need not sum to exactly 3 mm. Even one residual
    # bit would keep an unresolved source in a difference.
    knots = ORIGIN + Interval([0, 10 * SECOND, 20 * SECOND])
    targets = ORIGIN + Interval(np.array([0, 2, 3, 8, 12, 18]) * SECOND)
    shared = Source("zero", False)
    noise = Source("readings", True)
    samples = Quantity.from_responses(
        [3, 3, 8] * u.mm,
        {
            shared: [[3, -0.1], [3, -0.1], [3, 0.4]],
            noise: np.eye(3),
        },
    )

    result = interpolate_measurements(knots, samples, targets, max_gap=10 * u.s)
    y = result.values
    effects = y.responses

    assert_array_equal(y.nominal.magnitude[:4], [3, 3, 3, 3])
    assert_array_equal(effects[shared][:, 0].toarray().ravel(), [3] * 6)
    assert_array_equal(effects[shared][:4, 1].toarray().ravel(), [-0.1] * 4)
    assert_array_equal(effects[noise].toarray(), result.matrix.toarray())
    assert (y[1] - y[2]).uncertainty.missing == ()
    assert (y[4] - y[5]).uncertainty.missing == ("zero",)
    verify_linear_map(result.matrix, samples, y)


def test_distinct_responses_one_float_apart_remain_distinct():
    # The midpoint of these consecutive floats rounds to the upper,
    # even significand. A tolerance-based test could erase that change.
    lower = np.nextafter(1.0, 0.0)
    source = Source("slope", False)
    samples = Quantity.from_responses([1, 1] * u.mm, {source: [[lower], [1]]})
    target = ORIGIN + Interval([0, SECOND])

    result = interpolate_measurements(KNOTS[:2], samples, target, max_gap=2 * u.s)
    y = result.values

    assert_array_equal(y.responses[source].toarray().ravel(), [lower, 1])
    assert (y[1] - y[0]).uncertainty.missing == ("slope",)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "samples, targets, gap",
    [
        ([7, 7, np.nextafter(7.0, 0.0)], [1, 8], 5),
        ([7, 7, 6, 11], [1, 11], 5),
        ([3, 3, 1, 6], [2, 24], 10),
        ([3, 3, 1, np.nextafter(6.0, 0.0)], [2, 24], 10),
    ],
)
def test_constant_and_varying_responses_in_a_difference(samples, targets, gap, reverse):
    # The first response is constant. For the second, derive the exact
    # slope from the last two knots before rounding to the stored precision.
    slope = (Fraction(samples[-1]) - Fraction(samples[-2])) / gap
    expected = [samples[0], float(Fraction(samples[-2]) + slope * (targets[1] % gap))]
    missing = ("offset",) if expected[0] != expected[1] else ()
    seconds = np.arange(len(samples)) * gap
    if reverse:
        samples = samples[::-1]
        targets = seconds[-1] - np.array(targets[::-1])
        expected.reverse()
    epochs = ORIGIN + Interval(seconds * SECOND)
    times = ORIGIN + Interval(np.array(targets) * SECOND)
    offset = Source("offset", False)
    x = Quantity.from_responses(
        np.zeros(len(samples)) * u.mm, {offset: np.array(samples)[:, None]}
    )

    result = interpolate_measurements(epochs, x, times, max_gap=gap * u.s)
    y = result.values

    assert_array_equal(y.responses[offset].toarray().ravel(), expected)
    for change in (y[1] - y[0], y[0] - y[1]):
        assert change.uncertainty.missing == missing
        if missing:
            with pytest.raises(ValueError, match="offset"):
                change.covariance(change)
        else:
            assert change.covariance(change).m_as(u.mm**2) == 0
    verify_linear_map(result.matrix, x, y)


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("first, last", [(2, -3), (3, -7)])
def test_zero_crossing_and_adjacent_responses(first, last, known):
    # At t = first the unit-slope decrease reaches zero. Move the last
    # coefficient one step either side to give an exactly nonzero effect.
    span = first - last
    epochs = ORIGIN + Interval([0, span])
    times = ORIGIN + Interval([first])
    source = Source("slope", known)
    for end in (last, np.nextafter(last, 0.0), np.nextafter(last, -np.inf)):
        exact = Fraction(first, span) * (Fraction(end) - last)
        x = Quantity.from_responses(SAMPLES[:2], {source: [[first], [end]]})

        y = interpolate_measurements(epochs, x, times, max_gap=span * u.ns).values

        assert y.responses[source][0, 0] == float(exact)
        assert bool(y.uncertainty.missing) == (not known and bool(exact))


def test_display_conversion_does_not_introduce_a_missing_response():
    # Interpolate before scaling the responses. With rounded 0.03 and
    # -0.07 hPa a spurious residual survives the exact zero at 3/10.
    epochs = ORIGIN + Interval([0, 10])
    times = ORIGIN + Interval([0, 3, 10])
    key = Source("pressure", False)
    x = Quantity.from_responses([100000, 100010] * u.Pa, {key: [[3], [-7]]})

    result = interpolate_measurements(epochs, x.to(u.hPa), times, max_gap=10 * u.ns)
    y = result.values

    assert y.nominal.units == u.hPa
    assert y[1].uncertainty.missing == ()
    assert_array_equal(y.to(u.Pa).responses[key].toarray().ravel(), [3, 0, -7])
    assert_array_equal(y.to(u.Pa).nominal.magnitude, [100000, 100003, 100010])


def test_narrow_display_values_survive_at_knots():
    # A prior pressure conversion in binary32 can differ from converting
    # the same sample after promotion. Preserve the supplied knot values.
    key = Source("pressure", False)
    nominal = u.Quantity(np.array([100123.34, 100731.9], dtype=np.float32), u.Pa)
    x = Quantity.from_responses(nominal, {key: [[3], [-7]]}).to(u.hPa)
    epochs = ORIGIN + Interval([0, 10])
    target = ORIGIN + Interval([0, 3, 10])

    result = interpolate_measurements(epochs, x, target, max_gap=10 * u.ns)

    assert_array_equal(result.values.nominal.magnitude[::2], x.nominal.magnitude)
    assert result.values[1].uncertainty.missing == ()
    verify_linear_map(result.matrix, x, result.values)


@pytest.mark.parametrize("times", [[10, 0, 10], [10, 3, 0]])
def test_narrow_display_preserves_the_original_response_basis(times):
    # Computing (-7 * 0.01) * 100 introduces an unresolved residual in
    # pascals. Retain the original basis through selection and restoration.
    offset = Source("offset", False)
    nominal = u.Quantity(np.array([100123.34, 100731.9], dtype=np.float32), u.Pa)
    x = Quantity.from_responses(nominal, {offset: [[3], [-7]]})
    epochs = ORIGIN + Interval([0, 10])
    target = ORIGIN + Interval(times)

    y = interpolate_measurements(epochs, x.to(u.hPa), target, max_gap=10 * u.ns).values

    for sample in (y, QuantityState.capture(y).restore()):
        assert sample.original_unit == u.Pa
        original = sample.to(u.Pa)
        assert original.responses[offset][0, 0] == -7
        assert (original[0] - x[1]).uncertainty.missing == ()
        if 3 not in times:
            assert_array_equal(original.nominal.magnitude, nominal.magnitude[[1, 0, 1]])


def test_reinterpolating_converted_knots_preserves_cancellation():
    offset = Source("pressure", False)
    nominal = u.Quantity(np.array([100000, 100100], dtype=np.float32), u.Pa)
    x = Quantity.from_responses(nominal, {offset: [[3], [-7]]})
    epochs = ORIGIN + Interval([0, 10])
    target = ORIGIN + Interval([3])
    limit = 10 * u.ns

    knots = interpolate_measurements(epochs, x.to(u.hPa), epochs, max_gap=limit).values
    y = interpolate_measurements(epochs, knots, target, max_gap=limit).values

    assert_array_equal(knots.nominal.magnitude, [1000, 1001])
    assert_array_equal(knots.to(u.Pa).responses[offset].toarray().ravel(), [3, -7])
    for difference in (knots[1] - x[1], x[1] - knots[1]):
        assert difference.uncertainty.missing == ()
        assert difference.covariance(difference).m_as(u.Pa**2) == 0
    assert y.responses[offset][0, 0] == 0
    assert y.uncertainty.missing == ()


@pytest.mark.parametrize(
    "readings, original, display",
    [([32, 50], u.degF, u.degC), ([100000, 100100], u.Pa, u.mmHg)],
)
def test_displayed_knots_do_not_depend_on_other_targets(readings, original, display):
    key = Source("offset", False)
    raw = u.Quantity(np.asarray(readings, dtype=np.float32), original)
    x = Quantity.from_responses(raw, {key: [[3], [-7]]}).to(display)
    epochs = ORIGIN + Interval([0, 10])
    targets = ORIGIN + Interval([0, 3, 10])
    limit = 10 * u.ns

    selected = interpolate_measurements(epochs, x, epochs[:1], max_gap=limit).values
    mixed = interpolate_measurements(epochs, x, targets, max_gap=limit).values

    assert_array_equal(selected.nominal.magnitude, x.nominal.magnitude[:1])
    for result in (mixed, QuantityState.capture(mixed).restore()):
        assert_array_equal(result[::2].nominal.magnitude, x.nominal.magnitude)
        assert_array_equal(
            result.to(original).responses[key].toarray().ravel(), [3, 0, -7]
        )
        if display == u.degC:
            assert_array_equal(result.nominal.magnitude, [0, 3, 10])


def test_small_celsius_values_survive_selection_and_restore():
    # A 2 °C change over 10**14 ns gives exactly 2e-14 °C per tick.
    # The adjacent values cannot be distinguished in binary64 kelvin.
    raw = u.Quantity(np.array([272.15, 274.15], dtype=np.float32), u.K)
    key = Source("temperature", False)
    x = Quantity.from_responses(raw, {key: [[1], [-1]]}).to(u.degC)
    assert_array_equal(x.nominal.magnitude, [-1, 1])
    span = 10**14
    epochs = ORIGIN + Interval([0, span])
    target = ORIGIN + Interval(np.arange(-1, 2) + span // 2)

    mixed = interpolate_measurements(epochs, x, target, max_gap=span * u.ns).values

    expected = [-2e-14, 0, 2e-14]
    saved = QuantityState.capture(mixed)
    for result in (mixed, saved.restore()):
        assert_array_equal(result.nominal.magnitude, expected)
        assert_array_equal(result[::-1].nominal.magnitude, expected[::-1])
        assert result[1].uncertainty.missing == ()
        assert result[0].uncertainty.missing == ("temperature",)
        assert_array_equal(
            result.to(u.K).responses[key].toarray().ravel(), expected[::-1]
        )
        again = interpolate_measurements(
            target, result, target, max_gap=u.Quantity(1, u.ns)
        )
        assert_array_equal(again.values.nominal.magnitude, expected)

    # The signed responses must agree with the original scale, and an
    # altered estimate must still describe the same physical temperatures.
    changed = saved.nominal + 1 * u.delta_degC
    with pytest.raises(ValueError, match="origin"):
        replace(saved, nominal=changed).restore()
    saved.origin.effects[0].data[0] *= -1
    with pytest.raises(ValueError, match="origin"):
        saved.restore()


def test_nonzero_response_underflow_is_not_exact():
    # Half of the smallest positive binary64 number rounds to zero.
    source = Source("unresolved", False)
    x = Quantity.from_responses(SAMPLES[:2], {source: [[0], [np.nextafter(0.0, 1.0)]]})
    target = ORIGIN + Interval([SECOND])

    with pytest.raises(FloatingPointError, match="rounds to zero"):
        interpolate_measurements(KNOTS[:2], x, target, max_gap=2 * u.s)


@pytest.mark.parametrize("response", [False, True])
def test_display_conversion_cannot_erase_a_nonzero_interpolant(response):
    # At one per cent the interpolant is the least positive binary64
    # number in Pa. Its conversion to hPa would incorrectly give zero.
    small = np.nextafter(0.0, 1.0)
    effects = {}
    nominal = [0, 100 * small] * u.Pa
    if response:
        nominal = [100000, 100100] * u.Pa
        effects[Source("unresolved", False)] = [[0], [100 * small]]
    x = Quantity.from_responses(nominal, effects).to(u.hPa)
    epochs = ORIGIN + Interval([0, 100])

    # The second endpoint is still representable in the displayed unit.
    last = interpolate_measurements(epochs, x, epochs[1:], max_gap=100 * u.ns).values
    if response:
        assert last.uncertainty.missing == ("unresolved",)
    else:
        assert last.nominal.magnitude[0] == small
    with pytest.raises(FloatingPointError, match="rounds to zero"):
        interpolate_measurements(epochs, x, ORIGIN + Interval([1]), max_gap=100 * u.ns)


def test_equal_integer_nominals_round_to_binary64():
    # This integer lies halfway between two binary64 values. The even
    # significand is the lower one at both knots and the midpoint.
    value = 2**53 + 1
    samples = Quantity.from_responses([value, value] * u.nm, {})
    assert int(samples.nominal.magnitude[0]) == value

    y = interpolate_measurements(KNOTS[::2], samples, KNOTS, max_gap=4 * u.s).values

    assert y.nominal.dtype == np.float64
    assert [int(v) for v in y.nominal.m_as(u.nm)] == [2**53] * 3


def test_single_knot_and_no_extrapolation():
    x = Quantity([3] * u.mm, uncertainty=1)
    result = interpolate_measurements(KNOTS[:1], x, KNOTS[[0, 0]], max_gap=1 * u.ns)
    assert_array_equal(result.matrix.toarray(), [[1], [1]])
    assert_array_equal(result.gap_ns, [0, 0])
    assert (result.values[0] - result.values[1]).uncertainty.std.magnitude == 0

    for tick in (-1, 1):
        with pytest.raises(ValueError, match="bracket"):
            interpolate_measurements(
                KNOTS[:1], x, ORIGIN + Interval([0, tick]), max_gap=1 * u.s
            )


def test_source_order_at_nanosecond_resolution():
    close = Epoch(2451545, np.array([0, 1, 1.25]) / 86_400e9, scale="tai")
    for knots in (KNOTS[[0, 2, 1]], KNOTS[[0, 1, 1]], close):
        with pytest.raises(ValueError, match="strictly"):
            interpolate_measurements(knots, SAMPLES, KNOTS[:1], max_gap=1 * u.s)


def test_epoch_types_shapes_and_overflow():
    for bad in (ORIGIN, KNOTS[:0], KNOTS[:, None]):
        with pytest.raises(ValueError, match="vector"):
            interpolate_measurements(bad, SAMPLES, KNOTS, max_gap=1 * u.s)
        with pytest.raises(ValueError, match="vector"):
            interpolate_measurements(KNOTS, SAMPLES, bad, max_gap=1 * u.s)
    with pytest.raises(TypeError, match="Epoch"):
        interpolate_measurements(KNOTS, SAMPLES, [ORIGIN], max_gap=1 * u.s)

    distant = Epoch([2451545, 2651545], scale="tai")
    with pytest.raises(OverflowError, match="nanosecond"):
        interpolate_measurements(distant, SAMPLES[:2], KNOTS, max_gap=1 * u.s)
    with pytest.raises(OverflowError, match="nanosecond"):
        interpolate_measurements(KNOTS, SAMPLES, distant, max_gap=1 * u.s)


def test_invalid_measurements():
    with pytest.raises(TypeError, match="measurements"):
        interpolate_measurements(KNOTS, [1, 2, 3], KNOTS, max_gap=1 * u.s)
    for bad in (
        SAMPLES[:2],
        Quantity(1 * u.mm),
        SAMPLES[:, None],
        [1, 2, np.inf] * u.mm,
    ):
        with pytest.raises(ValueError):
            interpolate_measurements(KNOTS, bad, KNOTS, max_gap=1 * u.s)


def test_gap_conversion_at_the_boundary():
    target = ORIGIN + Interval([SECOND])
    # Seconds fit in float16 but the corresponding nanoseconds do not.
    limit = u.Quantity(np.float16(2), u.s)
    result = interpolate_measurements(KNOTS, SAMPLES, target, max_gap=limit)
    assert_array_equal(result.gap_ns, [2 * SECOND])
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(KNOTS, SAMPLES, target, max_gap=1e308 * u.s)


def test_equivalent_limits_on_a_long_gap():
    # Rounding the reciprocal of 1 ns before multiplying by the number
    # of seconds can shorten this exact upper bound by several ticks.
    duration = 365 * 86400
    span = duration * SECOND
    knots = ORIGIN + Interval([0, span])
    target = ORIGIN + Interval([span // 2])
    # The equivalent picosecond count is a Python integer wider than
    # uint64. Only the normalised nanosecond count needs to fit int64.
    for limit in (365 * u.day, duration * u.s, span * u.ns, (1000 * span) * u.ps):
        result = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=limit)
        assert_array_equal(result.gap_ns, [span])
        assert_array_equal(result.right_fraction, [0.5])


@pytest.mark.parametrize("fraction", [1, 3])
def test_exact_second_limits_and_adjacent_nanoseconds(fraction):
    # Both 2**24 + fraction/512 seconds and its integer nanosecond
    # count are exact, but their product in floating point loses one tick.
    seconds = 2**24 + fraction / 512
    limit = 2**24 * SECOND + fraction * (SECOND // 512)
    target = ORIGIN + Interval([1])
    for bound in (seconds * u.s, limit * u.ns):
        for gap in (limit - 1, limit):
            knots = ORIGIN + Interval([0, gap])
            result = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)
            assert_array_equal(result.gap_ns, [gap])
        with pytest.raises(ValueError, match="max_gap"):
            knots = ORIGIN + Interval([0, limit + 1])
            interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)


def test_subnanosecond_units_do_not_change_gap_decision():
    # Each integer count fits in int64. The nanosecond limit falls
    # between consecutive binary64 values, one tick below the gap.
    limit = 2**53 + 1
    knots = ORIGIN + Interval([0, limit + 1])
    target = ORIGIN + Interval([1])
    for bound in (limit * u.ns, (1000 * limit) * u.ps):
        with pytest.raises(ValueError, match="max_gap"):
            interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)


@pytest.mark.parametrize("ticks", [1.5, 2.5, 3.5])
def test_half_tick_limits_round_to_even(ticks):
    target = ORIGIN + Interval([1])
    allowed = round(ticks)
    for bound in (ticks * u.ns, int(1000 * ticks) * u.ps):
        knots = ORIGIN + Interval([0, allowed])
        accepted = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)
        assert_array_equal(accepted.gap_ns, [allowed])
        knots = ORIGIN + Interval([0, allowed + 1])
        with pytest.raises(ValueError, match="max_gap"):
            interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)


@pytest.mark.parametrize(
    "duration, ticks",
    [
        (0.0625, 62),  # 62.5 ns rounds to the even tick
        (17_280_000_000_000, 200 * 86400 * SECOND),
    ],
)
def test_duration_from_length_divided_by_speed(duration, ticks):
    # A nanometre divided by a millimetre per second is exactly a
    # microsecond. Dividing rounded scales separately moves the tie.
    target = ORIGIN + Interval([1])
    for limit in (duration * u.nm / (u.mm / u.s), duration * u.us):
        for gap in (ticks - 1, ticks):
            knots = ORIGIN + Interval([0, gap])
            result = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=limit)
            assert_array_equal(result.gap_ns, [gap])
        with pytest.raises(ValueError, match="max_gap"):
            knots = ORIGIN + Interval([0, ticks + 1])
            interpolate_measurements(knots, SAMPLES[:2], target, max_gap=limit)


@pytest.mark.parametrize(
    "limit, seconds",
    [
        (1 / u.nHz, 10**9),
        (10**15 * u.nanohour, 3600 * 10**6),
        (10**14 * u.ns * u.s / u.ms, 10**8),
        (6 * 10**10 * u.s**2 / u.minute, 10**9),
        (10**9 * u.day * u.us / u.s, 86_400_000),
        (10**8 * u.foot * u.s / u.inch, 12 * 10**8),
        (10**6 * u.km / u.kph, 3600 * 10**6),
        (10**6 * u.nautical_mile / u.knot, 3600 * 10**6),
        (200 * u.day * u.liter / u.dm**3, 200 * 86_400),
    ],
)
def test_exact_scale_of_prefixed_and_compound_gap_limits(limit, seconds):
    # Evaluating the compound scale in binary64 before multiplying
    # can shift an exact integer number of seconds by hundreds of ticks.
    span = seconds * SECOND
    target = ORIGIN + Interval([1])
    for bound in (limit, span * u.ns):
        knots = ORIGIN + Interval([0, span])
        accepted = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)
        assert_array_equal(accepted.gap_ns, [span])

        knots = ORIGIN + Interval([0, span + 1])
        with pytest.raises(ValueError, match="max_gap"):
            interpolate_measurements(knots, SAMPLES[:2], target, max_gap=bound)


def test_derived_volume_ratio_at_half_a_tick():
    # One litre is one cubic decimetre. The limit is 4882812.5 ns,
    # exactly halfway between two ticks, and the lower tick is even.
    limit = (5 / 1024) * u.liter * u.s / u.dm**3
    target = ORIGIN + Interval([1])
    allowed = ORIGIN + Interval([0, 4_882_812])
    refused = ORIGIN + Interval([0, 4_882_813])

    result = interpolate_measurements(allowed, SAMPLES[:2], target, max_gap=limit)
    assert_array_equal(result.gap_ns, [4_882_812])
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(refused, SAMPLES[:2], target, max_gap=limit)


@pytest.mark.parametrize(
    "limit, allowed",
    [
        ((9 / 1024) * u.delta_degF / (u.delta_degC / u.s), 4_882_812),
        ((15 / 1024) * u.delta_degC / (u.delta_degF / u.s), 26_367_188),
        (31_104_000 * u.delta_degF * u.s / u.delta_degC, 200 * 86_400 * SECOND),
    ],
)
def test_duration_from_temperature_differences(limit, allowed):
    # One Fahrenheit degree is exactly 5/9 of a Celsius degree.
    # The first two limits are half ticks with opposite rounding directions.
    target = ORIGIN + Interval([1])
    knots = ORIGIN + Interval([0, allowed])
    result = interpolate_measurements(knots, SAMPLES[:2], target, max_gap=limit)
    assert_array_equal(result.gap_ns, [allowed])

    longer = ORIGIN + Interval([0, allowed + 1])
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(longer, SAMPLES[:2], target, max_gap=limit)


@pytest.mark.parametrize("unit", [u.s / u.deg, u.s * u.rad, u.s / u.sr])
def test_gap_is_a_duration_without_angular_factors(unit):
    with pytest.raises(ValueError, match="max_gap"):
        interpolate_measurements(KNOTS, SAMPLES, KNOTS, max_gap=1 * unit)


def test_invalid_gap_even_at_knots():
    for bad in (None, 2, [2] * u.s):
        with pytest.raises(TypeError, match="max_gap"):
            interpolate_measurements(KNOTS, SAMPLES, KNOTS, max_gap=bad)
    for bad in (0, -1, 0.1, np.nan, np.inf, -np.inf, 1j, np.ma.masked, 2**63):
        with pytest.raises(ValueError, match="max_gap"):
            interpolate_measurements(
                KNOTS, SAMPLES, KNOTS, max_gap=u.Quantity(bad, u.ns)
            )
    with pytest.raises(ValueError, match="convert"):
        interpolate_measurements(KNOTS, SAMPLES, KNOTS, max_gap=1 * u.m)
