"""Restore clock and Earth orientation records without installed data files."""

import json

import numpy as np
import pytest

from thegeodesy.data import IERSTable
from thegeodesy.referencing import (
    EarthOrientation,
    Epoch,
    epoch_record,
    orientation_record,
    restore_epoch,
    restore_orientation,
)


def _json(record):
    return json.loads(json.dumps(record, allow_nan=False))


@pytest.mark.parametrize("shape", [(), (0, 2), (1, 3), (2, 1, 2)])
def test_epoch_record_preserves_all_axes(shape):
    n = np.arange(np.prod(shape, dtype=int)).reshape(shape)
    original = Epoch(2450000, n / 86_400e9, scale="tai", precision=8).to_scale("tt")
    data = _json(epoch_record(original))

    restored = restore_epoch(data)
    data["history"].clear()

    assert restored.shape == original.shape
    assert restored.history == original.history
    assert restored.precision == 8
    np.testing.assert_array_equal(original.jd1, restored.jd1)
    np.testing.assert_array_equal(original.jd2, restored.jd2)


def test_clock_steps_and_damage():
    leap = Epoch.from_iso("2016-12-31T23:59:60.000000001", scale="utc")
    saved = epoch_record(leap.to_scale("tai").to_scale("tt"))

    restored = restore_epoch(_json(saved))
    assert restored.to_scale("utc").isoformat() == leap.isoformat()
    assert [step.source for step in restored.history] == ["utc", "tai"]
    saved["history"][0]["source"] = "tt"
    with pytest.raises(ValueError, match="Damaged"):
        restore_epoch(saved)


@pytest.fixture
def grid():
    final = IERSTable(
        "IERS B",
        "final 1",
        "b" * 64,
        [57753, 57754],
        [0.1, 0.2],
        [0.2, 0.1],
        [-0.4, 0.6],
        ["B", "B"],
        ["B", "B"],
    )
    bulletin = IERSTable(
        "IERS A",
        "forecast 2",
        "a" * 64,
        [57755, 57756],
        [0.22, 0.21],
        [0.13, 0.14],
        [0.61, 0.62],
        ["I", "P"],
        ["P", "P"],
    )
    return EarthOrientation(final, bulletin, "ut1", "predicted")


def test_mixed_orientation_record(grid):
    times = Epoch.from_mjd([57755.25, 57753.75, 57754.25], scale="utc")
    data = _json(orientation_record(grid))
    restored = restore_orientation(data)

    assert restored.inputs_sha256 == grid.inputs_sha256
    assert restored.metadata == grid.metadata
    np.testing.assert_array_equal(
        restored.status(times), ["predicted", "final", "predicted"]
    )
    before, after = grid.rotation(times), restored.rotation(times)
    for attr in ("jd1", "jd2", "tt_minus_ut1"):
        np.testing.assert_array_equal(getattr(before, attr), getattr(after, attr))

    data["final"]["ut1_utc"][0] = 20.0
    assert grid.ut1_utc[0] == restored.ut1_utc[0] == -0.4
    with pytest.raises(ValueError, match="Damaged"):
        restore_orientation(data)


def test_final_only_and_changed_clock(grid, monkeypatch):
    from thegeodesy.referencing import _orientation

    data = orientation_record(EarthOrientation(grid.final, component="pole"))
    assert restore_orientation(data).bulletin is None
    monkeypatch.setattr(_orientation, "_leap_digest", lambda: "0" * 64)
    with pytest.raises(ValueError, match="clock"):
        restore_orientation(data)


@pytest.mark.parametrize("version", [True, 1.0, 2, None])
def test_unsupported_versions(version):
    data = epoch_record(Epoch(2451545, scale="tt"))
    with pytest.raises(ValueError, match="Unsupported"):
        restore_epoch({**data, "version": version})
    with pytest.raises(ValueError, match="fields"):
        restore_epoch({**data, "additional": None})


def test_changed_utc_table_cannot_relabel_noon(monkeypatch):
    from thegeodesy.referencing import _epochs

    noon = Epoch.from_iso("2016-12-31T12:00:00", scale="utc")
    saved = epoch_record(noon)
    monkeypatch.setattr(_epochs, "_leap_digest", lambda: "1" * 64)
    with pytest.raises(ValueError, match="UTC table"):
        restore_epoch(saved)
    with pytest.raises(ValueError, match="UTC table"):
        noon.isoformat()


def test_malformed_numeric_records(grid):
    from thegeodesy.referencing._records import _digest

    record = epoch_record(Epoch(2451545, scale="tt"))
    record.pop("sha256")
    record["jd1"] = [10**400]
    with pytest.raises(ValueError):
        restore_epoch({**record, "sha256": _digest(record)})
    data = orientation_record(grid)
    data.pop("sha256")
    data["final"]["x"][0] = True
    with pytest.raises(ValueError):
        restore_orientation({**data, "sha256": _digest(data)})
