"""Signed synthetic readings in µGal, times in elapsed seconds."""

import pytest

from thegeodesy.analysis.scatter import Segment, pooled_scatter


def test_pool_by_degrees_of_freedom():
    # Centred readings (-1,1), (-1,0,1). Opposite source responses
    # contribute 18 and a single +3 response contributes 6.
    a = Segment([0, 2], [10, 12], [dict(z=8, a=-3), dict(z=8, a=3)])
    b = Segment([0, 1, 3], [-1, 0, 1], [{}, {"b": 3}, {}])
    c = Segment([0], [500])
    result = pooled_scatter([a, b, c])
    assert (result.count, result.dof) == (6, 3)
    assert result.observed == 4 / 3
    assert result.predicted == 8
    # One subtraction after division, allow one ulp.
    assert result.excess == pytest.approx(-20 / 3, abs=1e-15, rel=0)


def test_missing_and_exact():
    assert pooled_scatter([]) == (0, 0, None, None, None)
    assert pooled_scatter([Segment([0], [9])]) == (1, 0, None, None, None)
    assert pooled_scatter([Segment([0, 2], [4, 4], [{}, None])]) == (
        2,
        1,
        0,
        None,
        None,
    )
    assert pooled_scatter([Segment([0, 2], [4, 4], [{}, {}])]) == (2, 1, 0, 0, 0)


@pytest.mark.parametrize(
    "t,y,r",
    [
        ([], [], None),
        ([0, 0], [1, 2], None),
        ([1, 0], [1, 2], None),
        ([0], [1, 2], None),
        ([0], [float("nan")], None),
        ([0], [1], []),
        ([0], [1], [{"a": float("inf")}]),
        ([0], [True], None),
        ([0], [1], [3]),
    ],
)
def test_invalid(t, y, r):
    with pytest.raises((ValueError, TypeError)):
        Segment(t, y, r)


@pytest.mark.parametrize("k, expected", [(1.2e154, 7.2e307), (1e-160, 5e-321)])
def test_scaled_pool(k, expected):
    runs = [Segment([0, 1], [0, k], [{}, {"z": k}])] * 3
    result = pooled_scatter(iter(runs))
    # k²/2 per degree of freedom. Allow four epsilons, no absolute floor.
    assert (result.count, result.dof) == (6, 3)
    assert result.observed == pytest.approx(expected, rel=9e-16, abs=0)
    assert result.predicted == result.observed
    assert result.excess == 0
