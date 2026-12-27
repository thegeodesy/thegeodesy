"""Gregorian dates, leap instants and physical time intervals."""

import numpy as np
import pytest

from thegeodesy.referencing import Epoch, Interval


def test_leap_calendar_and_elapsed_nanoseconds():
    labels = [
        "2016-12-31T23:59:59.999999999",
        "2016-12-31T23:59:60.000000000",
        "2016-12-31T23:59:60.999999999",
        "2017-01-01T00:00:00.000000000",
    ]
    utc = Epoch.from_iso(labels, scale="utc")
    tai = utc.to_scale("tai")
    tt = utc.to_scale("tt")

    assert np.all(utc + Interval(0) == utc)
    assert utc.isoformat().tolist() == labels
    assert tai.isoformat().tolist() == [
        "2017-01-01T00:00:35.999999999",
        "2017-01-01T00:00:36.000000000",
        "2017-01-01T00:00:36.999999999",
        "2017-01-01T00:00:37.000000000",
    ]
    assert tt[1].isoformat() == "2017-01-01T00:01:08.184000000"
    assert tt.to_scale("utc").isoformat().tolist() == labels
    assert (utc[0] + Interval(1)).isoformat() == labels[1]
    assert (utc[-1] + Interval(-1)).isoformat() == labels[2]
    np.testing.assert_array_equal((utc[1:] - utc[:-1]).nanoseconds, [1, 999999999, 1])
    with pytest.raises(ValueError, match="leap"):
        utc.to_datetime64()


def test_utc_day_is_one_quasi_day_but_86401_seconds():
    utc = Epoch.from_mjd([57753, 57754], scale="utc")
    assert (utc[1] - utc[0]).seconds == 86401
    np.testing.assert_array_equal(utc.mjd, [57753, 57754])
    assert utc[1].isoformat() == "2017-01-01T00:00:00.000000000"


def test_provenance_is_ordered_and_survives_slicing():
    utc = Epoch.from_iso(["2000-01-01T00:00:00Z", "2025-01-01"], scale="utc")
    tai = utc.to_scale("tai")
    tt = tai.to_scale("tt")

    assert utc.to_scale("utc") is utc
    assert utc.history == ()
    assert tai.history == tt.history[:1]
    assert tt[1].history == tt.history
    assert len(tai.history[0].leap_seconds_sha256) == 64
    assert tt.history[-1].leap_seconds_sha256 is None
    assert tt[0].isoformat() == "2000-01-01T00:01:04.184000000"
    with pytest.raises(ValueError, match="history"):
        Epoch(0, scale="utc", history=tt.history)


@pytest.mark.parametrize(
    "label",
    [
        "2017-02-29",
        "2020-13-01",
        "2017-01-01T23:59:60",
        "2016-12-31T23:58:60",
        "2016-12-31T23:59:61",
        "2016-12-31T24:00:00",
        "2016-12-31T00:00:00.1234567891",
        "2017-01-01T00:00:00+01:00",
        "2017-01-01junk",
    ],
)
def test_invalid_calendar(label):
    with pytest.raises(ValueError):
        Epoch.from_iso(label, scale="utc")


def test_clock_labels_are_not_interchangeable():
    for label in ("2016-12-31T23:59:60", "2000-01-01T12:00:00Z"):
        with pytest.raises(ValueError):
            Epoch.from_iso(label, scale="tai")
    with pytest.raises(ValueError):
        Epoch.from_iso(np.ma.array(["2016-12-31"], mask=True), scale="utc")
    with pytest.raises(ValueError):
        Epoch.from_iso("2025-01-01", scale="utc").to_scale("ut1")


def test_datetime_array_precision_and_overflow():
    times = np.array(
        [["2000-01-01", "2019-01-01T00:00:00.000000001"]], dtype="datetime64[ns]"
    )
    epochs = Epoch.from_datetime64(times, scale="utc", precision=0)

    assert epochs.shape == (1, 2)
    assert epochs[0, 1].isoformat() == "2019-01-01T00:00:00"
    np.testing.assert_array_equal(epochs.to_datetime64(), times)
    with pytest.raises(ValueError):
        Epoch.from_datetime64(np.datetime64("NaT", "ns"), scale="utc")
    with pytest.raises(ValueError, match="range"):
        Epoch.from_iso("1500-01-01", scale="tai").to_datetime64()


def test_fractional_utc_steps_before_1972():
    # A negative 50 ms adjustment and the positive 107.758 ms step
    # immediately before the introduction of whole leap seconds.
    labels = [
        "1961-07-31T12:00:00.000000000",
        "1971-12-31T12:00:00.000000000",
        "1971-12-31T23:59:60.050000000",
        "1972-01-01T00:00:00.000000000",
    ]
    utc = Epoch.from_iso(labels, scale="utc")
    assert utc.isoformat().tolist() == labels
    assert utc.to_scale("tai").to_scale("utc").isoformat().tolist() == labels
    with pytest.raises(ValueError, match="leap second"):
        Epoch.from_iso("1961-07-31T23:59:59.990", scale="utc")
