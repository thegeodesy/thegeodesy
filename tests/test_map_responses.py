"""Directed b minus a and unequal means in synthetic millimetres."""

from fractions import Fraction

import numpy as np
import pytest
from scipy import sparse

from thegeodesy import u
from thegeodesy.analysis.maps import apply_linear_map
from thegeodesy.metrology import Quantity, Source


def _reference(rows, values):
    return [
        float(sum(Fraction(w) * x for w, x in zip(row, values, strict=True)))
        for row in rows
    ]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("factory", [np.array, sparse.csr_array])
def test_signed_rows(sign, factory):
    rows = [
        [-1, 1, 0],
        [0.1, 0.2, 0.7],
        [0.75, 0, 0.25],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [-1, 1, 0],
        [0, 0, 0],
    ]
    readings = [3, 8, 13]
    zero = Source("zero", False)
    noise = Source("noise", True)
    direction = [2 * sign, -3 * sign, 0]
    x = Quantity.from_responses(
        readings * u.mm,
        {zero: [[0.1]] * 3, noise: np.column_stack([direction, [0, 0, 4], [0] * 3])},
    )
    y = apply_linear_map(factory(rows), x, input_order=("a", "b", "c"))
    # Four ulps at unit scale allow rounded products and addition.
    for actual, values in [
        (y.nominal.magnitude, readings),
        *zip(
            y.responses[noise].toarray().T, [direction, [0, 0, 4], [0] * 3], strict=True
        ),
    ]:
        np.testing.assert_allclose(
            actual, _reference(rows, values), rtol=4 * np.finfo(float).eps, atol=0
        )
    assert y.responses[zero].toarray().ravel().tolist() == [
        0,
        0.1,
        0.1,
        0.1,
        0.1,
        0.1,
        0,
        0,
    ]
    assert y[0].uncertainty.missing == ()
    assert y[1].uncertainty.missing == ("zero",)


def test_wide_sparse_basis(monkeypatch):
    width = 1_000_000
    source = Source("basis", True)
    response = sparse.csr_matrix(
        ([4, -2, 0], ([0, 2, 1], [width - 2, 2, 5])), shape=(3, width)
    )
    x = Quantity.from_responses([1, 2, 3] * u.mm, {source: response})

    def forbidden(*args, **kwargs):
        pytest.fail("dense response")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    y = apply_linear_map(
        [[0.25, 0.25, 0.5], [-1, 0, 1]], x, input_order=("a", "b", "c")
    )
    out = y.responses[source]
    assert out.shape == (2, width)
    assert out.count_nonzero() == 4
    assert (out[0, width - 2], out[0, 2], out[1, width - 2], out[1, 2]) == (
        1,
        -1,
        -4,
        -2,
    )


@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
def test_zero_gain_cancels_only_common_directions(factory):
    zero = Source("z", False)
    signal = Source("signal", True)
    tiny = 2.0**-60
    x = Quantity.from_responses(
        [8, 4, 12] * u.mm,
        {zero: [[0.1]] * 3, signal: [[0.1, tiny], [0.1, 0], [0.1, 0]]},
    )
    y = apply_linear_map(factory([[1, -0.75, -0.25]]), x, input_order=("a", "b", "c"))
    assert y.nominal[0] == 2 * u.mm
    assert y.responses[zero][0, 0] == 0
    assert y.responses[signal].toarray().tolist() == [[0, tiny]]
    assert y[0].uncertainty.missing == ()


@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
def test_small_signed_residuals(factory, order):
    zero = Source("z", False)
    signal = Source("signal", True)
    step = 2.0**-52
    rows = np.array([[1, 2**-54, -1], [1 + step, 0, -1]])
    response = np.array([[1 - step, 0], [0, 0], [1, 0]])
    x = Quantity.from_responses(
        np.array([8, 4, 12])[order] * u.mm,
        {zero: [[0.1]] * 3, signal: sparse.csr_matrix(response[order])},
    )
    y = apply_linear_map(
        factory(rows[:, order]), x, input_order=tuple("abc"[i] for i in order)
    )
    assert y.responses[zero][0, 0] == 0.1 * 2**-54
    assert y[0].uncertainty.missing == ("z",)
    # (1 + step)(1 - step) - 1 survives only if products retain low bits.
    assert y.responses[signal].toarray().tolist() == [[-step, 0], [-(step**2), 0]]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
@pytest.mark.parametrize("centre", [None, 1e308 * u.cm])
def test_extreme_gain(sign, factory, centre):
    source = Source("unknown", False)
    weight = sign * 1e308
    rows = [[weight, weight], [weight, -weight]]
    x = Quantity.from_responses([0.25, -0.25] * u.mm, {source: [[-0.25], [0.25]]})
    y = apply_linear_map(factory(rows), x, input_order=("a", "b"), centre=centre)

    expected = float(Fraction(weight) / 2)
    assert y.nominal.magnitude.tolist() == [0, expected]
    assert y.responses[source].toarray().tolist() == [[0], [-expected]]
    assert y[0].uncertainty.missing == ()
    assert y[1].uncertainty.missing == ("unknown",)


@pytest.mark.parametrize("sign", [-1, 1])
def test_duplicate_gain_beyond_binary64(sign):
    source = Source("unknown", False)
    weight = sign * 1e308
    matrix = sparse.coo_matrix(([weight, weight], ([0, 0], [0, 0])), shape=(1, 1))
    x = Quantity.from_responses([0.25] * u.mm, {source: [[-0.125]]})
    for row in (matrix, [[2 * Fraction(weight)]]):
        y = apply_linear_map(row, x, input_order=("a",), centre=2 * u.cm)
        assert y.nominal[0] == float(Fraction(weight) / 2) * u.mm
        assert y.responses[source][0, 0] == float(-Fraction(weight) / 4)
        assert y[0].uncertainty.missing == ("unknown",)


@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
def test_output_range(factory):
    source = Source("unknown", False)
    tiny = float.fromhex("0x1p-1074")
    x = Quantity.from_responses([0.0] * u.mm, {source: [[-tiny]]})
    with pytest.raises(FloatingPointError):
        apply_linear_map(factory([[0.5]]), x, input_order=("a",))
    with pytest.raises(OverflowError):
        apply_linear_map(
            factory([[1e308]]), Quantity.exact([2] * u.mm), input_order=("a",)
        )


@pytest.mark.parametrize("delta", [-(2**-54), 2**-53])
def test_unit_gain_midpoints(delta):
    source = Source("unknown", False)
    x = Quantity.from_responses([3, 3] * u.mm, {source: [[-3], [-3]]})
    y = apply_linear_map([[1, delta]], x, input_order=("a", "b"))
    assert y.nominal[0] == 3 * u.mm
    assert y.responses[source][0, 0] == -3


@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
def test_overflowing_products_cancel(factory):
    source = Source("unknown", False)
    x = Quantity.from_responses([2, -2, 3] * u.mm, {source: [[-4], [4], [-1]]})
    y = apply_linear_map(
        factory([[1e308, 1e308, -0.5]]), x, input_order=tuple("abc"), centre=1 * u.m
    )
    assert y.nominal[0] == -1.5 * u.mm
    assert y.responses[source][0, 0] == 0.5
    assert y[0].uncertainty.missing == ("unknown",)
