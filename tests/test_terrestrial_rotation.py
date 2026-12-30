"""Offline checks of the signed GCRS to ITRS transformation."""

import erfa
import numpy as np
import pytest

from thegeodesy.data import IERSTable
from thegeodesy.referencing import EarthOrientation, Epoch, celestial_to_terrestrial


def _grid(component, start, dut1, x=0.1, y=-0.2):
    n = len(dut1)
    flags = ["B"] * n
    table = IERSTable(
        "IERS B",
        "synthetic",
        "0" * 64,
        np.arange(start, start + n),
        [x] * n,
        [y] * n,
        dut1,
        flags,
        flags,
    )
    return EarthOrientation(table, component=component)


def test_signed_matrix():
    # ERFA 2.0.1 t_erfa_c.c, t_c2t06a. Force UT1 = TT on both sides
    # of the 2005 leap by setting synthetic UT1-UTC to TT-UTC.
    t = Epoch.from_mjd(53736, scale="tt")
    ut1 = _grid("ut1", 53735, [64.184, 65.184])
    pole = _grid(
        "pole", 53735, [0, 0], 2.55060238e-7 / erfa.DAS2R, 1.860359247e-6 / erfa.DAS2R
    )
    expected = [
        [-0.18103321283058973, 0.9834769806938592, 0.00006555550962998437],
        [-0.9834768134136215, -0.18103322036491308, 0.0005749800844905594],
        [0.0005773474024748546, 0.00003961816829632691, 0.9999998325501748],
    ]

    matrix = celestial_to_terrestrial(t, ut1=ut1, pole=pole)

    # Retain the reference test's absolute tolerance.
    np.testing.assert_allclose(matrix, expected, atol=1e-12, rtol=0)


def test_leap_second():
    t = Epoch.from_iso(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"],
        scale="utc",
    )
    ut1 = _grid("ut1", 57753, [-0.4, 0.6, 0.6])
    pole = _grid("pole", 57753, [0, 0, 0])

    matrix = celestial_to_terrestrial(t, ut1=ut1, pole=pole)
    steps = matrix[1:] @ matrix[:-1].swapaxes(-2, -1)

    # Negative coordinate rotation per SI second. Allow 1e-10 rad
    # for the small changing celestial pole and polar tilt.
    np.testing.assert_allclose(steps[:, 1, 0], -7.292115e-5, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-15, rtol=0)


@pytest.mark.parametrize("short", ["ut1", "pole"])
def test_partial_coverage(short):
    grids = {
        name: _grid(name, 59000, [0, 0] if name == short else [0, 0, 0])
        for name in ("ut1", "pole")
    }
    t = Epoch.from_mjd([[59000, 59001]], scale="utc")
    with pytest.raises(ValueError, match="coverage"):
        celestial_to_terrestrial(t, **grids)


def test_subsecond_rotation():
    # One microsecond is well below the spacing of single-float Julian dates.
    t = Epoch.from_iso(
        ["2020-05-31T12:00:00", "2020-05-31T12:00:00.000001"], scale="utc"
    )
    ut1 = _grid("ut1", 59000, [-0.2, -0.2])
    pole = _grid("pole", 59000, [0, 0])

    first, second = celestial_to_terrestrial(t, ut1=ut1, pole=pole)

    # Allow 0.1 per cent for round-off in the Earth rotation angle.
    np.testing.assert_allclose((second @ first.T)[1, 0], -7.292115e-11, rtol=1e-3)
