"""Epochs retain nanoseconds at midnight and across distant origins."""

from copy import deepcopy

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.referencing import Epoch, Interval


def test_origin_and_date_partitions():
    noon = Epoch(2451545, scale="tt")
    midnight = Epoch.from_mjd(51544, scale="tt")

    assert noon.mjd == 51544.5
    assert midnight == Epoch(2451544, 0.5, scale="tt")
    assert noon > midnight
    assert (noon - midnight).seconds == 43200
    assert (midnight - noon).seconds == -43200
    assert noon.shape == ()


def test_shift_across_midnight_and_select():
    origin = Epoch.from_mjd(51544, scale="tai", precision=7)
    ns = np.array([[-1, 0, 1], [12345, -12345, 1]])
    delta = Interval(ns)
    ns[:] = 42

    epochs = origin + delta
    reordered = epochs[:, [2, 0, 2]]

    assert epochs.shape == (2, 3)
    assert reordered.precision == 7
    assert np.all(epochs[0, :-1] < epochs[0, 1:])
    assert np.all(origin >= epochs[0, :2])
    assert np.all(epochs[0, 1:] >= origin)
    assert np.all(epochs[:, 0] != origin)
    np.testing.assert_array_equal(
        (reordered - origin).nanoseconds, [[1, -1, 1], [1, 12345, 1]]
    )
    for data in (deepcopy(delta).nanoseconds, epochs.jd1, deepcopy(epochs).jd2):
        with pytest.raises(ValueError):
            data.setflags(write=True)


@pytest.mark.parametrize("sign", [-1, 1])
def test_separate_fraction_over_decades(sign):
    start = Epoch(2451545, scale="tai")
    end = Epoch(2451545 + sign * 20000, np.arange(3) / 86_400e9, scale="tai")
    expected = sign * 20000 * 86_400_000_000_000 + np.arange(3)
    np.testing.assert_array_equal((end - start).nanoseconds, expected)
    np.testing.assert_array_equal((start - end).nanoseconds, -expected)


def test_signed_limits():
    start = Epoch(2451545, scale="tai")
    bounds = np.iinfo(np.int64)
    for limit in [bounds.max, bounds.min, [bounds.max, bounds.min]]:
        end = start + Interval(limit)
        np.testing.assert_array_equal((end - start).nanoseconds, limit)
    with pytest.raises(OverflowError, match="nanosecond"):
        start - (start + Interval(bounds.min))
    with pytest.raises(OverflowError, match="nanosecond"):
        Epoch(2651545, scale="tai") - start


@pytest.mark.parametrize(
    "bad", [np.inf, np.nan, np.ma.masked, True, "JD", 1j, 1 * u.m, 1e15]
)
def test_invalid_dates(bad):
    with pytest.raises(ValueError):
        Epoch(bad, scale="tt")


def test_ambiguous_arithmetic():
    with pytest.raises(ValueError, match="scale"):
        Epoch(0, scale="local")
    with pytest.raises(ValueError, match="precision"):
        Epoch(0, scale="tt", precision=10)
    with pytest.raises(ValueError, match="scales"):
        Epoch(0, scale="tt") - Epoch(0, scale="tai")
    for invalid in (1.0, np.uint64(2**63), 1 * u.ns):
        with pytest.raises(ValueError):
            Interval(invalid)


def test_small_backwards_shift_and_broadcasting():
    midnight = Epoch.from_mjd([[51544], [51545]], scale="tai")
    shifted = midnight + Interval([99, -1, 0])

    assert shifted.shape == (2, 3)
    assert np.all(shifted[:, 0] + Interval(-99) == midnight[:, 0])
    shifts = np.arange(-1000, 1001)
    assert np.all(midnight + Interval(shifts) + Interval(-shifts) == midnight)
    edge = Epoch(-1e9, scale="tt")
    assert ((edge + Interval(-1)) - edge).nanoseconds == -1
    with pytest.raises(OverflowError):
        Epoch([2451545, 2601545], scale="tai") - midnight


def test_nested_masks_cannot_be_discarded():
    masked = [np.ma.array([1], mask=True)]
    with pytest.raises(ValueError):
        Interval(masked)
    with pytest.raises(ValueError):
        Epoch(masked, scale="tai")
