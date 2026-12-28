"""Signed observation rows for absolute levels, differences and means."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.analysis import ObservationOperator, ObservationRow
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity

D = ObservationRow("difference", ("B", "A"), (-1, 1))
M = ObservationRow.mean({"C": 1.25, "A": -0.5, "B": 0.25})
A = ObservationRow("absolute", ("A",), (1,))
OP = ObservationOperator(("A", "C", "B"), {"d": D, "m": M, "a": A})


def test_centred_binary64_and_signed_sources():
    step = np.spacing(980000000.0)
    zero = Quantity(980000000 * u.uGal)
    q = zero + Quantity(np.array([1, 13, 5]) * step * u.uGal, uncertainty=1)
    result = OP.apply(ObservationVector(OP.ids, q))
    assert result.ids == ("d", "m", "a")
    d, m, a = (result.values[i] for i in range(3))
    assert m.uncertainty.missing
    x = Quantity.stack([d, m - a, a - zero])
    np.testing.assert_array_equal(x.nominal.magnitude / step, [-4, 16, 1])
    np.testing.assert_allclose(
        x.covariance(x).m_as(u.uGal**2),
        [[2, -1.75, 1], [-1.75, 3.875, -1.5], [1, -1.5, 1]],
        rtol=0,
        atol=1e-14,
    )


def test_detached_sparse_and_correlated_inputs():
    c = np.eye(3) + 2
    q = Quantity([3, 2, 7] * u.mm, covariance=c)
    matrix = OP.matrix
    h = np.array([[1, 0, -1], [-0.5, 1.25, 0.25], [1, 0, 0]])
    np.testing.assert_array_equal(matrix.toarray(), h)
    matrix.data[:] = 0
    y = OP.apply(ObservationVector(OP.ids, q)).values
    np.testing.assert_array_equal(OP.matrix.toarray(), h)
    np.testing.assert_allclose(y.nominal.magnitude, h @ [3, 2, 7])
    np.testing.assert_allclose(
        y.covariance(y).m_as(u.mm**2), h @ c @ h.T, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(y.covariance(q).m_as(u.mm**2), h @ c, rtol=0, atol=1e-14)


def test_normalisation_and_masks():
    row = ObservationRow.mean({"a": 0.5, "b": 0.500000000000009})
    assert sum(row.weights) == 1
    with pytest.raises(ValueError):
        ObservationRow.mean({"a": 0.5, "b": 0.50000000000002})
    for w in (
        [True, 0],
        [0.5, 0.500000000000009],
        [1, np.nan],
        [1],
        np.ma.array([1, 0]),
    ):
        with pytest.raises((ValueError, TypeError)):
            ObservationRow("mean", ("a", "b"), w)
    x = ObservationVector(OP.ids, Quantity.exact([1, 2, 3] * u.mm))
    for bad in (x.take(["B", "A", "C"]), x.with_mask([True, False, False])):
        with pytest.raises(ValueError):
            OP.apply(bad)
    for ids in (("A", "B"), ("A", "C", "B", "D")):
        with pytest.raises(ValueError):
            ObservationOperator(ids, OP.rows)


def test_temperature_difference():
    x = ObservationVector(("A", "B"), Quantity.exact(u.Quantity([13, 15], u.degC)))
    d = ObservationOperator(x.ids, {"d": D}).apply(x)
    assert d.values.nominal.units == u.delta_degC
    assert d.values.nominal.magnitude[0] == -2
    with pytest.raises(ValueError, match="linear"):
        ObservationOperator(x.ids, {"a": A, "d": D}).apply(x)


def test_zero_weight_excludes_unknown_and_common_gain_is_exact():
    common = Quantity(0 * u.mm)
    x = Quantity.stack([Quantity(1e308 * u.mm), common - 2 * u.mm, common - 1 * u.mm])
    mean = ObservationRow.mean({"a": 0, "b": 0.5, "c": 0.500000000000009})
    op = ObservationOperator(("a", "b", "c"), {"m": mean})
    q = op.apply(ObservationVector(op.ids, x)).values[0]
    assert (q - common).uncertainty.std.magnitude == 0
    assert q.nominal.magnitude == pytest.approx(-1.5)


def test_signed_source_cancels_without_residual():
    row = ObservationRow.mean({"A": 0.6, "B": 0.3, "C": 0.1})
    op = ObservationOperator(row.samples, {"m": row})
    source = Quantity(0.0, name="common")
    q = source * ([1, -2, 0] * u.m)
    result = op.apply(ObservationVector(op.ids, q))
    assert result.values.uncertainty.std.magnitude[0] == 0

    row = ObservationRow.mean({"A": 1, "B": -1, "C": 1})
    op = ObservationOperator(row.samples, {"m": row})
    q = Quantity.exact([1e18, 1e18, 1] * u.mm)
    assert op.apply(ObservationVector(op.ids, q)).values.nominal.magnitude[0] == 1
