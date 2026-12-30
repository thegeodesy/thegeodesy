"""Independent controls for replaying a fixed reduction in source order."""

from contextlib import nullcontext

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_array, csr_matrix, eye

from thegeodesy import u
from thegeodesy.analysis import ObservationOperator, ObservationRow, verify_linear_map
from thegeodesy.data import ObservationVector
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity, Source, propagate

EPS = np.finfo(float).eps


def _decision(accepted, reason="values"):
    return nullcontext() if accepted else pytest.raises(ValueError, match=reason)


@pytest.mark.parametrize(
    ("dtype", "start", "end", "wrapped"),
    [
        (np.uint32, 980_000_001, 980_000_000, 2**32 - 1),
        (np.int8, 127, -128, 1),
        (np.int64, -(2**63), 2**63 - 1, -1),
        (np.uint64, 2**64 - 1, 2**64 - 2, 2**64 - 1),
    ],
)
def test_directed_integer_difference_after_restoration(
    tmp_path, dtype, start, end, wrapped
):
    ids = ("start", "end")
    op = ObservationOperator(
        ids, {"change": ObservationRow("difference", ids, (-1, 1))}
    )
    drift = Source("drift", False)
    scale = Source("scale", True)
    raw = np.array([start, end], dtype=dtype)
    inputs = Quantity.from_responses(
        u.Quantity(raw, u.uGal), {drift: [[3], [3]], scale: [[1], [-2]]}
    )
    save_record(tmp_path / "readings", ObservationVector(ids, inputs))
    restored = load_record(tmp_path / "readings")
    assert restored.values.nominal.dtype == dtype

    # Check the exact integer result, including differences above 2**53.
    expected = end - start
    saved = Quantity.from_responses(u.Quantity([expected], u.uGal), {scale: [[-3]]})
    invalid = saved.with_nominal([float(wrapped)] * u.uGal)
    for observations in (ObservationVector(ids, inputs), restored):
        result = op.apply(observations).values
        assert result.nominal.m_as(u.uGal).item() == expected
        assert result.uncertainty.missing == ()
        assert result.responses[scale][0, 0] == -3
        for matrix in (op, op.matrix):
            for centre in (None, 0 * u.uGal):
                options = dict(centres=centre, summation_length=2, include_output=False)
                verify_linear_map(matrix, observations.values, saved, **options)
                with pytest.raises(ValueError, match="values"):
                    verify_linear_map(matrix, observations.values, invalid, **options)


@pytest.mark.parametrize(
    ("dtype", "level", "centre"),
    [
        (np.uint64, 2**64 - 1, 2**64 - 2),
        (np.int64, -(2**53) - 1, -(2.0**53)),
        (np.float64, 2.0**53, 2**53 + 1),
    ],
)
def test_large_integer_reading_or_centre_keeps_the_residual(dtype, level, centre):
    # The exact residual is ±1 even if both operands round to the same float.
    x = Quantity.from_responses(u.Quantity(np.array([level], dtype=dtype), u.mm), {})
    c = u.Quantity(centre, u.mm)
    expected = Quantity.exact([int(level) - int(centre)] * u.mm)
    op = ObservationOperator(("a",), {"a": ObservationRow("absolute", ("a",), (1,))})

    for matrix in (op, op.matrix):
        verify_linear_map(matrix, x, expected, centres=c)
        with pytest.raises(ValueError, match="values"):
            verify_linear_map(matrix, x, Quantity.exact([0] * u.mm), centres=c)


@pytest.mark.parametrize("converted", [False, True])
def test_response_overflow_is_an_arithmetic_failure(converted):
    ids = ("start", "end")
    op = ObservationOperator(
        ids, {"change": ObservationRow("difference", ids, (-1, 1))}
    )
    source = Source("drift", False)
    x = Quantity.from_responses([0, 0] * u.m, {source: [[-1e308], [1e308]]})
    y = Quantity.exact([0] * (u.mm if converted else u.m))

    for matrix in (op, op.matrix):
        with pytest.raises(FloatingPointError):
            verify_linear_map(matrix, x, y)


@pytest.mark.parametrize("make_matrix", [np.array, csr_array])
@pytest.mark.parametrize(
    ("n", "k", "default", "one_term"),
    [
        (1, 16, True, True),
        (1, 32, True, True),
        (1, 33, True, False),
        (1, 48, True, False),
        (1, 80, False, False),
        (10, 420, True, False),
    ],
)
def test_recorded_summation_bound(make_matrix, n, k, default, one_term):
    # One exact 1 µGal contribution. The input-only limit is 32 eps,
    # whereas the default counts n columns and both sides of the comparison.
    matrix = make_matrix([[1] + [0] * (n - 1)])
    x = Quantity.exact(np.ones(n) * u.uGal)
    y = Quantity.exact([1 + k * EPS] * u.uGal)

    with _decision(default):
        verify_linear_map(matrix, x, y)
    with _decision(one_term):
        verify_linear_map(matrix, x, y, summation_length=1, include_output=False)


def test_endpoint_contrast_counts_two_terms_per_signed_column():
    # End minus start, followed by two unused parameters. The nominal value
    # and first response are both 1 µGal, with a two-term limit of 64 eps.
    matrix = csr_matrix([[-1, 1, 0, 0]])
    source = Source("calibration", True)
    x = Quantity.from_responses(
        [0, 1, 7, 9] * u.uGal, {source: [[0, 1], [1, 3], [0, 0], [0, 0]]}
    )
    options = dict(summation_length=np.int64(2), include_output=False)
    y = Quantity.from_responses([1] * u.uGal, {source: [[1, 2]]})
    for k, accepted in [(64, True), (65, False)]:
        shifted = y.with_nominal([1 + k * EPS] * u.uGal)
        changed = Quantity.from_responses(y.nominal, {source: [[1 + k * EPS, 2]]})
        verify_linear_map(matrix, x, shifted, include_output=False)
        verify_linear_map(matrix, x, shifted, summation_length=2)
        verify_linear_map(matrix, x, changed)
        with _decision(accepted):
            verify_linear_map(matrix, x, shifted, **options)
        with _decision(accepted, "signed"):
            verify_linear_map(matrix, x, changed, **options)

    reversed_column = Quantity.from_responses(y.nominal, {source: [[-1, 2]]})
    for result in (y, reversed_column):
        np.testing.assert_array_equal(result.covariance(result).m_as(u.uGal**2), [[5]])
    with pytest.raises(ValueError, match="signed"):
        verify_linear_map(matrix, x, reversed_column, **options)
    with pytest.raises(ValueError, match="Unexplained"):
        verify_linear_map(matrix, x, y + Quantity(0 * u.uGal), **options)


def test_centred_mean_replays_values_and_responses_at_the_decision_limit():
    # In units of eps above 1 µGal, (3*3 + 2)/4 = 2.75 rounds to 3.
    # The first uncentred product loses 0.25 eps, leaving a tie at 2.5.
    ids = ("a", "b")
    mean = ObservationOperator(ids, {"mean": ObservationRow("mean", ids, (0.75, 0.25))})
    source = Source("offset", True)
    values = np.array([1 + 3 * EPS, 1 + 2 * EPS])
    x = Quantity.from_responses(values * u.uGal, {source: values[:, None]})
    expected = 1 + 3 * EPS
    options = dict(summation_length=2, include_output=False)

    # The bound is just over 64 eps. A one-step bias flips both decisions.
    for k, accepted in [(64, True), (-65, False)]:
        shifted = expected + k * EPS
        y = Quantity.from_responses([shifted] * u.uGal, {source: [[expected]]})
        z = Quantity.from_responses([expected] * u.uGal, {source: [[shifted]]})
        with _decision(accepted):
            verify_linear_map(mean, x, y, **options)
        with _decision(accepted, "signed"):
            verify_linear_map(mean, x, z, **options)
        with _decision(not accepted):
            verify_linear_map(mean.matrix, x, y, **options)
        with _decision(not accepted, "signed"):
            verify_linear_map(mean.matrix, x, z, **options)


def test_mean_precedes_conversion_to_the_comparison_unit():
    # The mean in mGal rounds from 1 + 1.5 eps to 1 + 2 eps (ties to even).
    # At 1000 µGal this is four steps above 1000. Converting first gives
    # three. The two-term input allowance spans 125 steps of 512 eps.
    ids = ("a", "b")
    mean = ObservationOperator(ids, {"mean": ObservationRow("mean", ids, (0.25, 0.75))})
    x = Quantity.exact([1, 1 + 2 * EPS] * u.mGal)
    for k, accepted in [(125, True), (126, False)]:
        y = Quantity.exact([1000 + (4 + k) * np.spacing(1000.0)] * u.uGal)
        with _decision(accepted):
            verify_linear_map(mean, x, y, summation_length=2, include_output=False)


def test_exact_centres_leave_a_common_response_in_the_mean_only():
    # The centred readings are 0 and 500 µGal. End minus start cancels
    # the unresolved 2 µGal response, while the mean has unit gain.
    ids = ("start", "end")
    rows = {
        "mean": ObservationRow("mean", ids, (0.25, 0.75)),
        "change": ObservationRow("difference", ids, (-1, 1)),
    }
    zero = Source("zero", False)
    x = Quantity.from_responses([1, 1.5] * u.mGal, {zero: [[0.002], [0.002]]})
    y = Quantity.from_responses([375, 500] * u.uGal, {zero: [[2], [0]]})

    verify_linear_map(
        ObservationOperator(ids, rows),
        x,
        y,
        centres=1000 * u.uGal,
        include_output=False,
    )


@pytest.mark.parametrize(
    "length",
    [
        0,
        -1,
        3,
        10**400,
        True,
        np.bool_(True),
        1.0,
        np.nan,
        np.inf,
        "1",
        np.array(1),
        np.timedelta64(1, "ns"),
    ],
)
def test_invalid_summation_length(length):
    x = Quantity.exact([1, 2] * u.mm)
    with pytest.raises(ValueError, match="summation_length"):
        verify_linear_map([[1, 0]], x, x[:1], summation_length=length)


def test_invalid_rounding_options():
    x = Quantity.exact([1] * u.mm)
    for flag in (0, 1, None, "False", np.array(False)):
        with pytest.raises(TypeError, match="include_output"):
            verify_linear_map([[1]], x, x, include_output=flag)
    with pytest.raises(ValueError, match="conversion_basis"):
        verify_linear_map([[1]], x, x, conversion_basis="other")


def test_signed_differences_after_independent_saves(tmp_path):
    # C, A, B in that order. B is shared by B-C and B-A. The common
    # unresolved offset cancels, so its zero response may be omitted.
    noise = Source("noise", True)
    zero = Source("zero", False)
    x = Quantity.from_responses(
        [0, 1, 2] * u.cm, {noise: 0.1 * eye(3), zero: np.ones((3, 1))}
    )
    matrix = csr_matrix([[-1, 0, 1], [0, -1, 1]])
    y = Quantity.from_responses([20, 10] * u.mm, {noise: matrix})
    save_record(tmp_path / "input", x)
    save_record(tmp_path / "output", y)
    x = load_record(tmp_path / "input")
    y = load_record(tmp_path / "output")
    verify_linear_map(matrix, x, y)

    reversed_y = (-y).with_nominal(y.nominal)
    np.testing.assert_array_equal(
        reversed_y.covariance(reversed_y).m_as(u.mm**2), [[2, 1], [1, 2]]
    )
    with pytest.raises(ValueError, match="signed"):
        verify_linear_map(matrix, x, reversed_y)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(matrix, x[[1, 0, 2]], y)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(matrix, x, y[[1, 0]])


def test_unknown_directions_must_match_even_at_zero_nominal_value():
    source = Source("drift", False)
    x = Quantity.from_responses([1, 1] * u.m, {source: [[1, 0], [0, 1e-20]]})
    row = [[-1, 1]]
    value = [0] * u.m

    def check(key, response):
        y = Quantity.from_responses(value, {key: [response]})
        verify_linear_map(row, x, y)

    check(source, [-1, 1e-20])
    for response in ([-1, 0], [-1, -1e-20], [1e-20, -1]):
        with pytest.raises(ValueError, match="signed"):
            check(source, response)
    with pytest.raises(ValueError, match="signed"):
        verify_linear_map(row, x, Quantity.exact(value))
    with pytest.raises(ValueError, match="Unexplained"):
        check(Source("drift", False), [-1, 1e-20])
    with pytest.raises(ValueError, match="Conflicting"):
        check(source, [-1])
    with pytest.raises(ValueError, match="Conflicting"):
        check(Source("drift", True, key=source.key), [-1, 1e-20])


def test_conversion_before_centring():
    x = Quantity([100000, 100000.25] * u.uGal, uncertainty=1)
    difference = Quantity.stack([x[1] - x[0]])
    displayed = x.to(u.mGal)
    # Rebuild from the displayed numbers to remove the cached original basis.
    readings = Quantity.from_responses(displayed.nominal, displayed.responses)
    matrix = csr_array([[-1, 1]])
    centres = [100000, 100000] * u.uGal
    verify_linear_map(matrix, readings, difference, centres=centres)
    verify_linear_map(
        matrix,
        readings,
        difference,
        centres=centres,
        summation_length=2,
        include_output=False,
        conversion_basis="recorded",
    )

    # Allow scaling round-off at 100000 µGal, but resolve 0.001 µGal.
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(
            matrix, readings + [0, 1e-6] * u.mGal, difference, centres=centres
        )


def test_conversion_allowance_follows_the_selected_input_unit():
    # Subtracting 1000 µGal leaves exact zeros. Each converted vector
    # contributes 4 eps times (1000 + 1000) µGal, independently of length.
    native = Quantity.exact([1000, 1000] * u.uGal)
    scaled = Quantity.exact([1, 1] * u.mGal)
    matrix = [[-1, 1]]
    centre = 1000 * u.uGal
    for x, original, recorded in (
        (native, False, False),
        (native.to(u.mGal), False, True),
        (scaled.to(u.uGal), True, False),
        (scaled, True, True),
    ):
        y = Quantity.exact([8000 * EPS] * u.uGal)
        with _decision(original):
            verify_linear_map(matrix, x, y, centres=centre)
        with _decision(recorded):
            verify_linear_map(
                matrix,
                x,
                y,
                centres=centre,
                include_output=False,
                conversion_basis="recorded",
            )

    for x, limit in [(native, 8000), (scaled, 16000)]:
        for k, accepted in [(limit, True), (limit + 1, False)]:
            y = Quantity.exact([k * EPS] * u.uGal)
            with _decision(accepted):
                verify_linear_map(
                    matrix, x, y, centres=1 * u.mGal, include_output=False
                )


def test_exact_centring_does_not_hide_a_small_error():
    readings = Quantity.exact([1e12, 1e12 + 2] * u.mm)
    result = Quantity.exact([2] * u.mm)
    verify_linear_map([[0, 1]], readings, result, centres=1e12 * u.mm)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(
            [[0, 1]], readings, result + [1e-5] * u.mm, centres=1e12 * u.mm
        )


def test_rounding_of_intermediate_values_and_responses():
    # Two independently rounded endpoints share nearly the same response
    # to the first reading. Subtraction exposes their rounding errors.
    x = Quantity([0, 6, 16] * u.mm, uncertainty=1.3)
    delta = 2.0**-50
    coefficients = [[-1, 1, 0], [-1 + delta, 0, 1]]
    endpoints = propagate([6, 16] * u.mm, (x, coefficients))
    y = Quantity.stack([endpoints[1] - endpoints[0]])
    matrix = csr_matrix([[delta, -1, 1]])
    stages = [([[-1, 1]], endpoints.to(u.cm))]

    with pytest.raises(ValueError, match="signed"):
        verify_linear_map(matrix, x, y)
    verify_linear_map(matrix, x, y, intermediates=stages)
    with pytest.raises(ValueError, match="signed"):
        verify_linear_map(matrix, x, (-y).with_nominal(y.nominal), intermediates=stages)

    # Nominal rounding occurs before taking the difference as well.
    base = 2.0**40
    pair = Quantity.exact(np.array([base, base + 0.1]) * u.mm)
    result = Quantity.stack([pair[1] - pair[0]])
    exact = Quantity.exact([0.1] * u.mm)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map([[1]], exact, result)
    verify_linear_map([[1]], exact, result, intermediates=[([[-1, 1]], pair)])


def test_separately_rounded_endpoints_in_an_input_only_bound():
    # Rounding 2**40 + 0.1 to a grid of 2**-12 µGal adds 410 grid steps.
    # End minus start exposes that rounding in both value and sensitivity.
    source = Source("scale", True)
    base = 2.0**40
    step = 410 * 2.0**-12

    def measurements(values):
        return Quantity.from_responses(
            values * u.uGal, {source: np.array(values)[:, None]}
        )

    x = measurements([base, 0.1])
    endpoints = measurements([base, base + step])
    y = measurements([step])
    contrast = [[-1, 1]]
    options = dict(summation_length=2, include_output=False)
    verify_linear_map([[1, 0], [1, 1]], x, endpoints, **options)
    verify_linear_map(contrast, endpoints, y, **options)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map([[0, 1]], x, y, **options)
    with pytest.raises(ValueError, match="signed"):
        verify_linear_map([[0, 1]], x, y.with_nominal([0.1] * u.uGal), **options)
    verify_linear_map([[0, 1]], x, y, intermediates=[(contrast, endpoints)], **options)


def test_sparse_directions_remain_sparse(monkeypatch):
    size = 10000
    response = csr_matrix(([1.0], ([0], [size - 1])), shape=(1, size))
    x = Quantity.from_responses([3] * u.m, {Source("grid", True): response})

    def forbid_dense(*args, **kwargs):
        pytest.fail("Densified a sparse response")

    monkeypatch.setattr(csr_matrix, "toarray", forbid_dense)
    verify_linear_map(eye(1), x, x)


def test_duplicate_coefficients_sum_in_binary64():
    # Converting COO to CSR in int8 would turn 200 into -56.
    weights = np.array([100, 100], dtype=np.int8)
    matrix = coo_matrix((weights, ([0, 0], [0, 0])), shape=(1, 1))
    x = Quantity([1] * u.mm, uncertainty=1)
    verify_linear_map(matrix, x, 200 * x)
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(matrix, x, -56 * x)


def test_overflow_cannot_pass_a_comparison():
    y = Quantity.exact([0] * u.m)
    with pytest.raises(FloatingPointError):
        verify_linear_map([[2, -2]], Quantity.exact([1e308, 1e308] * u.m), y)
    source = Source("offset", False)
    huge = Quantity.from_responses([1, 1] * u.m, {source: [[1e308], [1e308]]})
    with pytest.raises(FloatingPointError):
        verify_linear_map([[2, -2]], huge, y)


def test_only_used_rounding_scales_must_be_finite():
    # Counting the output would overflow. The input-only bound is finite.
    x = Quantity.exact([1e308] * u.m)
    verify_linear_map([[1]], x, x, include_output=False)

    # The difference cancels but its sum of magnitudes overflows.
    matrix = csr_array([[-1, 1]])
    y = Quantity.exact([0] * u.m)
    response = Source("common", False)
    for values in (
        Quantity.exact([1e308, 1e308] * u.m),
        Quantity.from_responses([1, 1] * u.m, {response: [[1e308], [1e308]]}),
    ):
        with pytest.raises(FloatingPointError):
            verify_linear_map(
                matrix, values, y, summation_length=2, include_output=False
            )

    ids = ("a", "b", "c")
    mean = ObservationOperator(ids, {"mean": ObservationRow("mean", ids, (1, -1, 1))})
    with pytest.raises(FloatingPointError):
        verify_linear_map(mean, Quantity.exact([1e308, -1e308, -1e308] * u.m), y)


def test_invalid_map_inputs():
    x = Quantity.exact([1, 2] * u.mm)
    y = Quantity.exact([1] * u.mm)
    for matrix in (
        [[1]],
        [[1, 0], [1, 0]],
        [[True, False]],
        [[True, 0]],
        [np.array([1, 0]) * u.percent],
        [np.ma.array([1, 0], mask=[False, True])],
        [["1", "0"]],
        [[1j, 0]],
        [[1, np.inf]],
        [[1, 0]] * u.m,
        np.ma.array([[1, 0]], mask=[[False, True]]),
    ):
        with pytest.raises((TypeError, ValueError)):
            verify_linear_map(matrix, x, y)
    for invalid in (x.nominal, x[0], Quantity.exact([1, 2] * u.s)):
        with pytest.raises((TypeError, ValueError)):
            verify_linear_map([[1, 0]], invalid, y)
    for invalid in (y.nominal, y[0], Quantity.exact(u.Quantity([1], u.degC))):
        with pytest.raises((TypeError, ValueError)):
            verify_linear_map([[1, 0]], x, invalid)
    for invalid in (0, u.mm, u.Quantity(np.array(False), u.mm), [0] * u.mm, 0 * u.s, x):
        with pytest.raises((TypeError, ValueError)):
            verify_linear_map([[1, 0]], x, y, centres=invalid)
    with pytest.raises(ValueError):
        verify_linear_map([[1, 0]], x, y, intermediates=[([[1]], x)])
