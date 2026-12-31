"""Direct enumeration of signed pairs in µGal and seconds."""

import pytest

from thegeodesy.analysis.scatter import Segment, lagged_pairs


def test_edges_and_sources():
    run = Segment([0, 1, 3], [0, 2, 5], [dict(z=7, x=-2), dict(z=7, x=2), dict(z=7)])
    empty, short, long = lagged_pairs([run], [0, 1, 3, 4])
    assert empty == (0, 1, 0, None, None, None, None, None)
    # Lags 1,2 have changes 2,3 and source differences 4,-2.
    assert short[:6] == (1, 3, 2, 3.25, 5, -1.75)
    assert long[:6] == (3, 4, 1, 12.5, 2, 10.5)
    assert long.symmetric == 0
    assert long.cosine is None


def test_unequal_norms_and_resets():
    runs = [Segment([0, 1], [1, -2]), Segment([0, 1], [2, -4]), Segment([0], [3])]
    (result,) = lagged_pairs(runs, [0, 2])
    assert result.pairs == 2
    assert result.predicted is result.excess is None
    assert result.symmetric == -0.8
    # Two square roots and divisions, allow four binary64 epsilons.
    assert result.cosine == pytest.approx(-1, abs=9e-16, rel=0)


def test_sparse_window_and_missing():
    run = Segment(range(20000), [0] * 20000)
    (result,) = lagged_pairs([run], [1, 2])
    assert result.pairs == 19999
    assert result.symmetric is result.cosine is None
    a, b = lagged_pairs([Segment([0, 1, 100], [1, 1, 2], [{}, {}, None])], [0, 2, 100])
    assert a.predicted == 0
    assert b.pairs == 1 and b.predicted is None


@pytest.mark.parametrize("edges", [[], [0], [0, 0], [2, 1], [-1, 2], [0, float("nan")]])
def test_invalid_edges(edges):
    with pytest.raises(ValueError):
        lagged_pairs([], edges)


@pytest.mark.parametrize("k", [1.0, 1e154, 1e-170])
def test_equal_nonzero_pair(k):
    (result,) = lagged_pairs([Segment([0, 1], [k, k])], [0, 2])
    assert result.symmetric == result.cosine == 1.0


def test_independent_column_scales():
    runs = [Segment([0, 1], [1e-200, 1e150]), Segment([0, 1], [2e-200, -2e150])]
    (result,) = lagged_pairs(runs, [0, 2])
    # Normalised columns (1, 2) and (1, -2) give -3/5.
    assert result.cosine == pytest.approx(-0.6, abs=9e-16, rel=0)


@pytest.mark.parametrize(
    "k, n, expected",
    [(1.2e154, 3, 7.2e307), (1.5e154, 1, 1.125e308), (1e-160, 1, 5e-321)],
)
def test_scaled_half_square(k, n, expected):
    runs = [Segment([0, 1], [0, k], [{}, {"z": k}])] * n
    (result,) = lagged_pairs(iter(runs), [0, 2])
    assert result.pairs == n
    assert result.observed == pytest.approx(expected, rel=9e-16, abs=0)
    assert result.predicted == result.observed
    assert result.excess == result.symmetric == 0
    assert result.cosine is None


@pytest.mark.parametrize("k", [1e-170, 1e154])
def test_signed_products(k):
    # The product is -2k² and the squared norms sum to 5k².
    (result,) = lagged_pairs(
        [Segment([0, 1], [k, -2 * k])] * 4 + [Segment([0, 1], [0, 0])] * 8, [0, 2]
    )
    assert result.symmetric == -0.8
    assert result.cosine == -1
