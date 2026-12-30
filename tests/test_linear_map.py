"""Independent controls for replaying a fixed reduction in source order."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_array, csr_matrix, eye

from thegeodesy import u
from thegeodesy.analysis import verify_linear_map
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import Quantity, Source, propagate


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

    # Allow scaling round-off at 100000 µGal, but resolve 0.001 µGal.
    with pytest.raises(ValueError, match="values"):
        verify_linear_map(
            matrix, readings + [0, 1e-6] * u.mGal, difference, centres=centres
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
