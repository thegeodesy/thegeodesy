"""Independent selection and signed source checks."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.metrology import Quantity, Source


def test_permutation_commutes_with_cross_covariance_and_preserves_basis():
    # Three observations, two signed directions and a separate readout error.
    matrix = np.array([[2, 1], [-3, 0], [0, -4]])
    source = Source("calibration", True)
    values = Quantity.from_responses([5, 6, 7] * u.mm, {source: matrix})
    noise = Quantity(np.zeros(3) * u.mm, uncertainty=[1, 2, 3])
    ids = ["A-1", "B", "A-2"]
    mask = np.array([False, True, False])
    rows = ObservationVector(ids, values + noise, mask)
    ids.reverse()
    mask[:] = True

    ordered = rows.take(["A-2", "A-1", "B"], require_all=True)
    result = ordered.values
    p = np.eye(3)[[2, 0, 1]]
    covariance = matrix @ matrix.T + np.diag([1, 4, 9])

    assert ordered.mask == (False, False, True)
    assert ordered.active.ids == ("A-2", "A-1")
    np.testing.assert_array_equal(result.nominal.m_as(u.mm), [7, 5, 6])
    np.testing.assert_array_equal(result.responses[source].toarray(), p @ matrix)
    np.testing.assert_array_equal(
        result.covariance(result).m_as(u.mm**2), p @ covariance @ p.T
    )
    np.testing.assert_array_equal(
        result.covariance(rows.values).m_as(u.mm**2), p @ covariance
    )
    selected = ordered.active.values
    np.testing.assert_array_equal(
        selected.responses[source].toarray(), (p @ matrix)[:2]
    )
    assert rows.ids == ("A-1", "B", "A-2")


def test_unresolved_responses_survive_mask_and_unit_round_trip():
    source = Source("unknown", False)
    values = Quantity.from_responses([1, 3, 8] * u.m, {source: [[1], [-1], [1]]})
    rows = ObservationVector(["one", "two", "three"], values.to(u.ft))
    kept = rows.with_mask([False, True, False]).active.values.to(u.m)

    assert kept.uncertainty.missing == ("unknown",)
    assert not (kept[1] - values[0]).uncertainty.missing
    assert (kept[0] - values[1]).uncertainty.missing
    hidden = rows.with_mask([True] * 3)
    with pytest.raises(ValueError, match="All observations"):
        _ = hidden.active
    assert hidden.with_mask(None).active.ids == rows.ids


@pytest.mark.parametrize(
    "bad", ["ab", {"a", "b"}, {"a": 1}, [], ["a", "a"], ["a", " "], ["a", 2]]
)
def test_invalid_identity(bad):
    with pytest.raises((TypeError, ValueError)):
        ObservationVector(bad, Quantity.exact([1, 2] * u.m))


def test_selection_and_shape_fail_closed():
    vector = Quantity.exact([1, 2] * u.m)
    rows = ObservationVector(["a", "b"], vector)
    with pytest.raises(TypeError):
        rows.take(["a"], require_all=0)
    with pytest.raises(TypeError):
        rows.with_mask(np.ma.array([True, False], mask=[False, True]))
    with pytest.raises(KeyError):
        rows.take(["a", "c"])
    with pytest.raises(ValueError):
        rows.with_mask([False, True]).take(["a"], require_all=True)
    with pytest.raises(ValueError):
        rows.take(["b", "b"])
    for flags in ([0, 1], [True], [[True], [False]]):
        with pytest.raises(ValueError):
            rows.with_mask(flags)
    for value in (vector, vector[0]):
        with pytest.raises(ValueError):
            ObservationVector(["only"], value)
    assert rows.take(["b"]).values.nominal.shape == (1,)
