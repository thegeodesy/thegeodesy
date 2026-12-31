"""Regular synthetic rates, positive upwards in mm/s."""

from math import sqrt

import pytest

from thegeodesy.analysis.scatter import Segment, overlapping_allan_deviation


def test_enumerated_block_means():
    run = Segment([0, 2, 4, 6, 8], [0, 2, 4, 8, 12])
    # Means 1,3,6,10 give differences 5 and 7. Second run adds zero.
    other = Segment([0, 2, 4, 6], [80] * 4)
    result = overlapping_allan_deviation([run, other], 2, 2)
    assert result == (4, 3, sqrt(74 / 6))
    assert overlapping_allan_deviation([run], 2, 3) == (6, 0, None)


def test_split_missing():
    with pytest.raises(ValueError, match="Split"):
        overlapping_allan_deviation([Segment([0, 1, 3], [1, 2, 8])], 1, 1)
    runs = [Segment([0, 1], [1, 2]), Segment([3], [8])]
    assert overlapping_allan_deviation(runs, 1, 1) == (1, 1, sqrt(0.5))


@pytest.mark.parametrize("step,m", [(0, 1), (1, 0), (1, True), (1, 1.5)])
def test_invalid_grid(step, m):
    with pytest.raises(ValueError):
        overlapping_allan_deviation([], step, m)


def test_overlapping_reference():
    reference = overlapping_allan_deviation.__doc__
    assert "section 5.2.4" in reference
    assert "square root of equation (10)" in reference


@pytest.mark.parametrize(
    "k, n, expected",
    [
        (1e-170, 1, 7.071067811865475e-171),
        (1.5e154, 1, 1.0606601717798213e154),
        (1.2e154, 3, 8.48528137423857e153),
    ],
)
def test_scaled_deviation(k, n, expected):
    runs = [Segment([0, 1], [0, k])] * n
    result = overlapping_allan_deviation(iter(runs), 1, 1)
    assert result.count == n
    assert result.deviation == pytest.approx(expected, rel=9e-16, abs=0)


def test_difference_exceeds_float_range():
    run = Segment([0, 1], [-1e308, 1e308])
    result = overlapping_allan_deviation([run], 1, 1)
    assert result.deviation == pytest.approx(1.4142135623730951e308, rel=9e-16, abs=0)
