"""Fixed calendar and Earth rotation controls, independent of live data."""

from datetime import date, timedelta

import numpy as np

from thegeodesy.data import IERSTable
from thegeodesy.referencing import EarthOrientation, Epoch


def test_sofa_clock_comparison():
    # IAU SOFA Board, Time Scale and Calendar Tools, C edition, revision
    # 1.63 (2023), section 4.4, https://www.iausofa.org/s/sofa_ts_c.pdf.
    # Fix DUT1 at the example value, independent of subsequent EOP revisions.
    clock = Epoch.from_iso("2006-01-15T21:24:37.500000", scale="utc", precision=6)
    table = IERSTable(
        "IERS B",
        "synthetic",
        "0" * 64,
        [53750, 53751],
        [0, 0],
        [0, 0],
        [0.3341, 0.3341],
        ["B", "B"],
        ["B", "B"],
    )

    rotation = EarthOrientation(table).rotation(clock)

    assert clock.to_scale("tai").isoformat() == "2006-01-15T21:25:10.500000"
    assert clock.to_scale("tt").isoformat() == "2006-01-15T21:25:42.684000"
    # Compare UT1 against the printed clock to half a microsecond.
    seconds = ((rotation.jd1 - 2453750.5) + rotation.jd2) * 86400
    np.testing.assert_allclose(
        seconds, 21 * 3600 + 24 * 60 + 37.834100, rtol=0, atol=0.5e-6
    )
    np.testing.assert_allclose(
        rotation.tt_minus_ut1, 60 + 42.684 - 37.8341, rtol=0, atol=0.5e-6
    )


def test_positive_step_against_civil_clock():
    # Section 4.2 of the same SOFA edition, positive leap at the end of 2008.
    tai = Epoch.from_iso("2009-01-01T00:00:33.700", scale="tai", precision=3)
    assert tai.to_scale("utc").isoformat() == "2008-12-31T23:59:60.700"


def test_elapsed_seconds_from_gregorian_day_counts():
    # Independently count Gregorian days. The three UTC leaps in this
    # window occurred at the ends of June 2012, June 2015 and December 2016.
    start = date(2010, 1, 1)
    days = [start + timedelta(days=i) for i in range(3653)]
    steps = (date(2012, 7, 1), date(2015, 7, 1), date(2017, 1, 1))
    counts = [
        (day - start).days * 86400 + sum(day >= step for step in steps) for day in days
    ]
    utc = Epoch.from_iso([day.isoformat() for day in days], scale="utc")

    np.testing.assert_array_equal(
        (utc - utc[0]).nanoseconds, np.array(counts, dtype=np.int64) * 10**9
    )
