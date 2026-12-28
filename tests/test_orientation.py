"""Daily interpolation at the final/rapid and rapid/forecast transitions."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from thegeodesy.data import IERSTable
from thegeodesy.referencing import EarthOrientation, Epoch, Interval, select_orientation


@pytest.fixture
def final():
    return IERSTable(
        "IERS B",
        "edition 1",
        "1" * 64,
        [57752, 57753, 57754],
        [0.0, 0.1, 0.2],
        [0.2, 0.0, -0.2],
        [-0.40, -0.40, 0.60],
        ["B"] * 3,
        ["B"] * 3,
    )


@pytest.fixture
def bulletin():
    # Overlapping estimates are deliberately inconsistent with C04.
    return IERSTable(
        "IERS A",
        "edition 2",
        "2" * 64,
        [57754, 57755, 57756, 57757],
        [9.0, 0.3, 0.4, 0.5],
        [9.0, -0.4, -0.6, -0.8],
        [9.0, 0.602, 0.604, 0.606],
        ["I", "I", "I", "P"],
        ["I", "I", "P", "P"],
    )


def test_independent_quality_and_overlap(final, bulletin):
    epochs = Epoch.from_mjd([57755.5, 57753.5, 57754.5, 57755.5], scale="utc")
    pole = select_orientation(
        epochs, final, bulletin=bulletin, component="pole", policy="predicted"
    )
    rotation = select_orientation(
        epochs, final, bulletin=bulletin, component="ut1", policy="predicted"
    )

    assert pole.status(epochs).tolist() == ["rapid", "final", "rapid", "rapid"]
    assert rotation.status(epochs).tolist() == [
        "predicted",
        "final",
        "rapid",
        "predicted",
    ]
    assert pole.metadata["status"] == "rapid"
    assert rotation.metadata["bulletin_version"] == "edition 2"
    assert pole.inputs_sha256 == {"iers_b": "1" * 64, "iers_a": "2" * 64}
    assert pole.mjd[-1] == 57756 and rotation.mjd[-1] == 57757
    x, y = pole.pole(epochs)
    np.testing.assert_allclose(x, [0.35, 0.15, 0.25, 0.35], rtol=3e-16)
    np.testing.assert_allclose(y, [-0.5, -0.1, -0.3, -0.5], rtol=3e-16)
    np.testing.assert_allclose(
        rotation.rotation(epochs).tt_minus_ut1,
        [68.581, 68.584, 68.583, 68.581],
        rtol=3e-16,
    )
    with pytest.raises(ValueError, match="quality"):
        pole.rotation(epochs)
    with pytest.raises(ValueError, match="rapid"):
        select_orientation(
            epochs, final, bulletin=bulletin, component="ut1", policy="rapid"
        )


def test_final_when_possible_and_no_extrapolation(final, bulletin):
    start, end = Epoch.from_mjd([57752, 57754], scale="utc")
    before = end + Interval(-1)
    grid = select_orientation(
        before, final, bulletin=bulletin, component="ut1", policy="predicted"
    )
    assert grid.inputs_sha256 == {"iers_b": "1" * 64}
    assert grid.status(start).item() == "final"
    assert grid is select_orientation(start, final, component="ut1")
    assert grid.days[-1] == np.datetime64("2017-01-01")
    np.testing.assert_array_equal(grid.tai_utc, [36, 36, 37])
    np.testing.assert_allclose(grid.tt_utc, [68.184, 68.184, 69.184])
    with pytest.raises(ValueError, match="coverage"):
        grid.check_coverage(start, previous_day=True)
    for outside in (start + Interval(-1), end):
        with pytest.raises(ValueError, match="coverage"):
            grid.pole(outside)
        with pytest.raises(ValueError, match="coverage"):
            grid.rotation(outside)
    for col in (grid.mjd, grid.days, grid.x, grid.tai_utc):
        with pytest.raises(ValueError):
            col.setflags(write=True)


def test_leap_step_on_uniform_rotation_clock(final, bulletin):
    epochs = Epoch.from_iso(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01"], scale="utc"
    )
    grid = select_orientation(
        epochs, final, bulletin=bulletin, component="ut1", policy="rapid"
    )
    rotation = grid.rotation(epochs)

    # Compare seconds relative to midnight without collapsing to a single JD.
    seconds = ((rotation.jd1 - 2457754.5) + rotation.jd2) * 86400
    # Two roundings of a fractional day, plus the conversion to seconds.
    np.testing.assert_allclose(seconds, [-1.4, -0.4, 0.6], atol=4e-11, rtol=0)
    np.testing.assert_allclose(rotation.tt_minus_ut1, 68.584, rtol=3e-16)


def test_invalid_grids_and_epochs(final, bulletin):
    with pytest.raises(ValueError, match="consecutive"):
        EarthOrientation(final, replace(bulletin, mjd=bulletin.mjd + 2), policy="rapid")
    with pytest.raises(ValueError, match="predicted"):
        EarthOrientation(final, policy="nearest")
    with pytest.raises(ValueError, match="pole"):
        EarthOrientation(final, component="other")
    for bad in (Epoch(2457754, scale="tai"), Epoch([], scale="utc"), 57753):
        with pytest.raises(ValueError, match="UTC"):
            select_orientation(bad, final, component="pole")


def test_shifted_leap_boundary(final):
    grid = EarthOrientation(replace(final, mjd=[57202, 57203, 57204]))
    midnight = Epoch.from_iso("2015-07-01", scale="utc")
    leap = midnight + Interval(-1_000_000_000)
    epochs = leap + Interval([999_999_999, 1_000_000_000, 1_000_000_001])

    assert epochs[0] < midnight and epochs[1] == midnight and epochs[2] > midnight
    rotation = grid.rotation(epochs[0])
    assert not deepcopy(grid).x.flags.writeable
    assert not deepcopy(rotation).jd2.flags.writeable
    for instant in epochs[1:]:
        with pytest.raises(ValueError, match="coverage"):
            grid.check_coverage(instant)
