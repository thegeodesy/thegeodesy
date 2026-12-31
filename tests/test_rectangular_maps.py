"""Synthetic lengths in mm, ordered by ID without spatial or time axes."""

import numpy as np
import pytest
from scipy import sparse

from thegeodesy import u
from thegeodesy.analysis.maps import apply_linear_map
from thegeodesy.metrology import Quantity, Source

IDS = ("a", "b", "c")


@pytest.mark.parametrize("centre", [None, 0 * u.cm, (2**60 + 1) * u.mm])
def test_integer_origin(centre):
    level = 2**60
    x = Quantity.from_responses(
        u.Quantity(np.arange(3, dtype=np.int64) + level, u.mm), {}
    )
    assert x.nominal.dtype == np.int64
    y = apply_linear_map(
        [[-1, 1, 0], [0, -2, 2], [1, 0, 0]], x, input_order=IDS, centre=centre
    )
    assert y.nominal.units == u.mm
    assert y.nominal.magnitude.tolist() == [1, 2, level]


def test_duplicate_sparse_weights():
    weights = sparse.coo_matrix(
        (np.array([100, 100, 0], dtype=np.int8), ([0] * 3, [0, 0, 2])), shape=(2, 3)
    )
    x = Quantity.exact([2, 3, 4] * u.mm)
    y = apply_linear_map(weights, x, input_order=IDS, centre=1 * u.cm)
    assert y.nominal.magnitude.tolist() == [400, 0]


@pytest.mark.parametrize(
    "order", ["abc", set(IDS), ("a", "b"), ("a", "a", "c"), ("a", " ", "c")]
)
def test_invalid_order(order):
    with pytest.raises((ValueError, TypeError)):
        apply_linear_map(np.eye(3), Quantity.exact([1, 2, 3] * u.mm), input_order=order)


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(2),
        [1, 2, 3],
        [[True, 0, 0]],
        [[0, np.nan, 1]],
        sparse.csr_matrix([[0, np.inf, 1]]),
        np.eye(3) * u.m,
    ],
)
def test_invalid_matrix(matrix):
    with pytest.raises((ValueError, TypeError)):
        apply_linear_map(matrix, Quantity.exact([1, 2, 3] * u.mm), input_order=IDS)


@pytest.mark.parametrize("centre", [3, 1 * u.s, [1, 2, 3] * u.mm, np.inf * u.mm])
def test_invalid_origin(centre):
    with pytest.raises((TypeError, ValueError)):
        apply_linear_map(
            np.eye(3), Quantity.exact([1, 2, 3] * u.mm), input_order=IDS, centre=centre
        )


@pytest.mark.parametrize("factory", [np.array, sparse.csr_matrix])
@pytest.mark.parametrize("centre", [None, 0 * u.mm, 1 * u.cm])
def test_rounded_unit_gain_keeps_small_weight(factory, centre):
    source = Source("s", True)
    x = Quantity.from_responses([float(2**54), 0.0] * u.mm, {source: [[2**54], [0]]})
    y = apply_linear_map(
        factory([[2**-54, 1]]), x, input_order=("a", "b"), centre=centre
    )
    assert y.nominal[0] == 1 * u.mm
    assert y.responses[source][0, 0] == 1


@pytest.mark.parametrize("kind", ["coo", "csr", "csc", "bsr"])
@pytest.mark.parametrize("container", ["matrix", "array"])
@pytest.mark.parametrize("large", [float(2**54), 2**63 - 1])
@pytest.mark.parametrize("centre", [None, 1 * u.cm])
def test_duplicate_difference(kind, container, large, centre):
    zero = Source("z", False)
    signal = Source("signal", True)
    x = Quantity.from_responses(
        [8, 4, 12] * u.mm, {zero: [[0.1]] * 3, signal: [[-2], [3], [0]]}
    )
    factory = getattr(sparse, f"{kind}_{container}")
    for terms in ([large, 1, -large], [large, -large, 1]):
        data = [*terms, -1]
        storage = {
            "coo": (data, ([0] * 4, [0, 0, 0, 1])),
            "csr": (data, [0, 0, 0, 1], [0, 4]),
            "bsr": (np.array(data).reshape(-1, 1, 1), [0, 0, 0, 1], [0, 4]),
            "csc": (data, [0] * 4, [0, 3, 4, 4]),
        }
        matrix = factory(storage[kind], shape=(1, 3))
        matrix.has_canonical_format = True
        y = apply_linear_map(matrix, x, input_order=IDS, centre=centre)

        # Exact row [1, -1, 0] acts on both readings and signed directions.
        assert y.nominal[0] == 4 * u.mm
        assert y.responses[signal][0, 0] == -5
        assert y.responses[zero][0, 0] == 0
        assert y[0].uncertainty.missing == ()


@pytest.mark.parametrize("value", [True, 1j, np.inf, np.nan])
def test_invalid_duplicate_coefficients(value):
    matrix = sparse.coo_array(([value, value], ([0, 0], [1, 1])), shape=(1, 3))
    with pytest.raises((TypeError, ValueError)):
        apply_linear_map(matrix, Quantity.exact([1, 2, 3] * u.mm), input_order=IDS)


@pytest.mark.parametrize("factory", [np.asarray, sparse.csr_matrix, sparse.coo_array])
@pytest.mark.parametrize("high", [2**54 + 1, 2**63 - 1])
def test_integer_gain(factory, high):
    zero = Source("z", False)
    signal = Source("signal", True)
    x = Quantity.from_responses(
        [1, 1, 1] * u.mm, {zero: [[1]] * 3, signal: [[-2], [-2], [-3]]}
    )
    # The adjacent weights differ by one, even at the signed limits.
    rows = [[high, 1 - high, -1], [high, -high - 1, 1], [high, 1 - high, 0]]
    y = apply_linear_map(factory(np.array(rows, dtype=np.int64)), x, input_order=IDS)
    assert y.nominal.magnitude.tolist() == [0, 0, 1]
    assert y.responses[zero].toarray().ravel().tolist() == [0, 0, 1]
    assert y.responses[signal].toarray().ravel().tolist() == [1, -1, -2]
    assert [y[i].uncertainty.missing for i in range(3)] == [(), (), ("z",)]


@pytest.mark.parametrize("factory", [np.asarray, sparse.csr_array, sparse.coo_matrix])
def test_unsigned_products(factory):
    high = 2**64 - 1
    weights = np.array([[high, high - 1, 1], [high, high - 1, 0]], dtype=np.uint64)
    source = Source("s", True)
    x = Quantity.from_responses([1, -1, -1] * u.mm, {source: [[-1], [1], [1]]})
    y = apply_linear_map(factory(weights), x, input_order=IDS)
    assert y.nominal.magnitude.tolist() == [0, 1]
    assert y.responses[source].toarray().ravel().tolist() == [0, -1]


def test_unrounded_coefficients():
    high = 2**54
    x = Quantity.exact([1, 1, 1] * u.mm)
    duplicate = sparse.coo_matrix(
        ([high, 1, -high, -1], ([0] * 4, [0, 0, 1, 2])), shape=(1, 3)
    )
    for matrix in ([[high + 1, -float(high), -1]], duplicate):
        assert apply_linear_map(matrix, x, input_order=IDS).nominal[0] == 0 * u.mm


def test_extended_products():
    step = np.finfo(np.longdouble).eps
    row = np.array([[1 + step, -1, 0]], dtype=np.longdouble)
    x = Quantity.exact([1, 1, 1] * u.mm)
    for matrix in (row, sparse.csr_matrix(row), sparse.coo_matrix(row)):
        assert apply_linear_map(matrix, x, input_order=IDS).nominal[0] == step * u.mm


@pytest.mark.parametrize("factory", [np.asarray, sparse.csr_matrix, sparse.coo_matrix])
def test_single_product_rounds_only_once(factory):
    weight = 2**54 + 1
    source = Source("s", True)
    x = Quantity.from_responses([3, 0, 0] * u.mm, {source: [[-3], [0], [0]]})
    y = apply_linear_map(factory([[weight, 0, 0]]), x, input_order=IDS)
    assert y.nominal[0] == float(3 * weight) * u.mm
    assert y.responses[source][0, 0] == float(-3 * weight)


class _UnitFloat(float):
    unit = "s"


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "value",
    [
        np.timedelta64(2, "ns"),
        np.timedelta64(0, "ps"),
        np.datetime64("2000-01-01"),
        np.bool_(False),
        True,
        2 + 0j,
        np.ma.masked,
        np.array(np.timedelta64(2, "ns")),
        np.array(2j),
        2 * u.s,
        u.mm,
        _UnitFloat(2),
    ],
)
def test_invalid_raw_coefficient(value):
    x = Quantity.exact([3, 4] * u.mm)
    with pytest.raises((TypeError, ValueError)):
        apply_linear_map([[value, 0]], x, input_order=("a", "b"))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[2, 0]], dtype="timedelta64[ns]"),
        np.ma.array([[2, 0]], mask=False),
        [np.ma.array([2, 0], mask=False)],
        [[2, 0] * u.s],
        sparse.coo_matrix(([True, False], ([0, 0], [0, 0])), shape=(1, 2)),
    ],
)
def test_invalid_coefficient_container(matrix):
    with pytest.raises((TypeError, ValueError)):
        apply_linear_map(matrix, Quantity.exact([3, 4] * u.mm), input_order=("a", "b"))


@pytest.mark.filterwarnings("error")
def test_invalid_sparse_duplicates():
    matrix = sparse.lil_matrix((1, 2))
    matrix.rows[0] = [0, 0]
    matrix.data[0] = [1, np.timedelta64(2, "ns")]
    with pytest.raises((TypeError, ValueError)):
        apply_linear_map(matrix, Quantity.exact([3, 4] * u.mm), input_order=("a", "b"))


@pytest.mark.parametrize("factory", [sparse.coo_matrix, sparse.coo_array])
def test_coo_difference(factory):
    x = Quantity.exact([3, 2] * u.mm)
    y = apply_linear_map(factory([[1, -1]]), x, input_order=("a", "b"))
    assert y.nominal[0] == 1 * u.mm


@pytest.mark.parametrize("factory", [sparse.coo_matrix, sparse.coo_array])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("bad", ["negative", "upper", "float", "short", "rank"])
def test_invalid_coordinates(factory, axis, bad, monkeypatch):
    signal = Source("s", True)
    x = Quantity.from_responses([8, 4, 12] * u.mm, {signal: [[2], [3], [7]]})
    matrix = factory([[1, 0, 0]])
    invalid = np.array(
        {
            "negative": [-1],
            "upper": [matrix.shape[axis]],
            "float": [0.0],
            "short": [],
            "rank": [[0]],
        }[bad],
        dtype=float if bad == "float" else int,
    )
    # Expose the raw buffer without passing through version-specific setters.
    monkeypatch.setattr(
        factory, ("row", "col")[axis], property(lambda self: invalid), raising=False
    )
    matrix.has_canonical_format = True
    with pytest.raises(ValueError):
        apply_linear_map(matrix, x, input_order=IDS)


@pytest.mark.parametrize("container", ["matrix", "array"])
@pytest.mark.parametrize("kind", ["csr", "csc", "bsr"])
@pytest.mark.parametrize(
    "bad", ["start", "end", "decreasing", "dtype", "index", "length"]
)
def test_invalid_compressed_storage(container, kind, bad):
    matrix = getattr(sparse, f"{kind}_{container}")(np.eye(3))
    matrix.has_canonical_format = True
    if bad == "start":
        matrix.indptr[0] = 1
    elif bad == "end":
        matrix.indptr[-1] = 2
    elif bad == "decreasing":
        matrix.indptr[1:3] = [2, 1]
    elif bad == "dtype":
        matrix.indptr = matrix.indptr.astype(float)
    elif bad == "index":
        matrix.indices[0] = 3
    else:
        matrix.indices = matrix.indices[:-1]
    with pytest.raises(ValueError):
        apply_linear_map(matrix, Quantity.exact([8, 4, 12] * u.mm), input_order=IDS)


@pytest.mark.parametrize("container", ["matrix", "array"])
@pytest.mark.parametrize("kind", ["lil", "dok", "dia"])
def test_sparse_storage(container, kind):
    matrix = getattr(sparse, f"{kind}_{container}")([[1, -1, 0]])
    signal = Source("s", True)
    x = Quantity.from_responses([8, 4, 12] * u.mm, {signal: [[2], [3], [7]]})
    y = apply_linear_map(matrix, x, input_order=IDS)
    assert y.nominal[0] == 4 * u.mm
    assert y.responses[signal][0, 0] == -1
    if kind == "lil":
        matrix.rows[0][0] = -1
    elif kind == "dok":
        matrix._dict[0, 3] = 1
    else:
        matrix.offsets = matrix.offsets[:-1]
    with pytest.raises(ValueError):
        apply_linear_map(matrix, x, input_order=IDS)
