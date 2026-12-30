"""Offline geometric ephemeris regression and frame checks."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.celestial import body_positions
from thegeodesy.data import IERSTable
from thegeodesy.referencing import EarthOrientation, Epoch, celestial_to_terrestrial

# PyERFA 2.0.1.5 regression controls in km at J2000 + 8000.25 TT days.
# Direct moon98, epv00 and plan94 calls with a J2000 split, geocentric
# TDB-TT = -0.001056241099 s and trxp(bp00 bias, planet) before subtraction.
# These check implementation consistency, not independent ephemeris accuracy.
_CONTROLS = {
    "moon": [-321587.216942, 189480.168961, 121429.979512],
    "sun": [-63796416.457454, -122152773.014801, -52951961.594618],
    "mercury": [-98186577.985931, -176331882.57319, -78329697.031168],
    "venus": [20622584.110797, -58530742.43249, -29665947.221692],
    "mars": [-249807845.108244, -256530704.281732, -109568960.959346],
    "jupiter": [618164017.090682, -398290624.839146, -187906216.189348],
    "saturn": [957788865.903468, -1102160326.639076, -501742543.859125],
    "uranus": [2104075467.149296, 1722854462.383381, 724417356.668248],
    "neptune": [4367173455.428246, -663263234.305714, -384734318.098008],
}


# Independent geometric controls in km from the JPL DE440s kernel
# https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp
# SHA256 c1c7feeab882263fc493a9d5a5b2ddd71b54826cdf65d8d17a76126b260a49f2
# TT at J2000 and 2017-01-01T00:01:08.184 (the 2016 UTC leap second).
# Astropy 8.0.3 provided the geocentric TDB split for jplephem 2.24.
# Subtract 0->3 + 3->399 from 0->10 or 0->planet barycentre (1,2,4-8).
# For the Moon take 3->301 minus 3->399. Round each component to 1 m.
#
# First entry per body is the tolerance on the vector norm in km. Allow
# slightly more than the Moon98 and heliocentric EPV00 comparison maxima
# (31.7 and 11.2 km) and five times each PLAN94 RMS against DE200, from
# ERFA 2.0.1 routine notes. These are checks at two dates, not error bounds.
_DE440S = {
    "moon": (
        35,
        [-291608.385, -266716.833, -76102.487],
        [259679.027, -273640.377, -103931.587],
    ),
    "sun": (
        13,
        [26499033.674, -132757417.339, -57556718.471],
        [26871850.358, -132697689.326, -57525507.545],
    ),
    "mercury": (
        1_670,
        [7037307.315, -192685385.111, -87549491.15],
        [5420080.27, -95921185.984, -35656068.156],
    ),
    "venus": (
        5_300,
        [-80957460.378, -139679946.111, -53870531.424],
        [96780757.413, -55938703.562, -27411890.041],
    ),
    "mars": (
        38_450,
        [234547174.316, -132547798.168, -63085880.785],
        [229532124.743, -78100236.91, -37953724.209],
    ),
    "jupiter": (
        358_500,
        [625066617.273, 276628932.777, 103337628.652],
        [-774932820.491, -279077754.362, -100748370.722],
    ),
    "saturn": (
        995_000,
        [984884157.895, 790958240.742, 282744147.102],
        [-252650450.661, -1501982288.337, -611084457.684],
    ),
    "uranus": (
        2_820_000,
        [2185474053.433, -2003668220.094, -907525453.318],
        [2770382636.22, 953878192.476, 379583323.394],
    ),
    "neptune": (
        790_000,
        [2541545462.203, -3570531521.471, -1527270176.298],
        [4265889955.186, -1436170306.101, -696581415.61],
    ),
}


@pytest.mark.parametrize("name", _DE440S)
def test_geocentric_vectors_against_de440s(name):
    epochs = Epoch.from_iso(
        ["2000-01-01T11:58:55.816", "2016-12-31T23:59:60"], scale="utc"
    )
    limit, first, second = _DE440S[name]

    result = body_positions(epochs, name, ephemeris="erfa")

    residual = result.vectors[name].m_as(u.km) - [first, second]
    assert np.all(np.linalg.norm(residual, axis=-1) < limit)


@pytest.mark.parametrize("name", _CONTROLS)
def test_scalar(name):
    t = Epoch.from_mjd(59544.75, scale="tt")
    result = body_positions(t, name.title(), ephemeris="erfa")

    assert result.epochs is t
    assert result.axes == "GCRS-aligned"
    assert result.centre == "Earth"
    assert result.ephemeris == "erfa"
    assert result.convention == "simultaneous geometric"
    assert result.time_scales == {name: "tt" if name == "moon" else "tdb"}
    assert result.ut1 is result.pole is None
    vector = result.vectors[name]
    assert vector.shape == (3,)
    assert vector.units == u.m
    # Allow 5 cm for rounding and platform differences, well below
    # the displacement from using TT in place of TDB for the Sun.
    np.testing.assert_allclose(
        vector.to(u.km).magnitude, _CONTROLS[name], rtol=0, atol=5e-5
    )


def test_terrestrial_grid():
    t = Epoch.from_mjd([[59000.75, 59000.25], [59000, 59000.75]], scale="utc")
    flags = ["B", "B"]
    table = IERSTable(
        "IERS B",
        "synthetic",
        "1" * 64,
        [59000, 59001],
        [0.1, 0.2],
        [-0.3, 0.4],
        [-0.4, -0.41],
        flags,
        flags,
    )
    ut1 = EarthOrientation(table)
    pole = EarthOrientation(table, component="pole")
    names = ["mars", "moon", "sun"]

    result = body_positions(
        t, names, ephemeris="erfa", frame="terrestrial", ut1=ut1, pole=pole
    )

    assert result.axes == "ITRS"
    assert result.ut1 is ut1 and result.pole is pole
    assert list(result.vectors) == names
    for index in np.ndindex(t.shape):
        rotation = celestial_to_terrestrial(t[index], ut1=ut1, pole=pole)
        scalar = body_positions(t[index].to_scale("tt"), names, ephemeris="erfa")
        for name, vector in result.vectors.items():
            assert vector.shape == (2, 2, 3)
            expected = rotation @ scalar.vectors[name].magnitude
            # Allow a few rounding errors at planetary distances.
            np.testing.assert_allclose(
                vector[index].magnitude, expected, atol=0.001, rtol=0
            )


@pytest.mark.parametrize(
    "names", [[], ["Sun", "sun"], "earth", "pluto", ["moon", 1], None]
)
def test_names(names):
    with pytest.raises(ValueError, match="body"):
        body_positions(Epoch.from_mjd(59000, scale="tt"), names, ephemeris="erfa")


def test_explicit_inputs():
    t = Epoch.from_mjd(59000, scale="tt")
    with pytest.raises(TypeError):
        body_positions(t, "sun")
    with pytest.raises(ValueError, match="ephemeris"):
        body_positions(t, "sun", ephemeris="auto")
    with pytest.raises(ValueError, match="frame"):
        body_positions(t, "sun", ephemeris="erfa", frame="unknown")
    with pytest.raises(ValueError, match="grids"):
        body_positions(t, "sun", ephemeris="erfa", frame="terrestrial")
    with pytest.raises(ValueError, match="grids"):
        body_positions(t, "sun", ephemeris="erfa", pole=0)
    with pytest.raises(ValueError, match="non-empty"):
        body_positions(Epoch.from_mjd([], scale="tt"), "moon", ephemeris="erfa")


def test_tt_limits():
    t = Epoch.from_mjd([33282, 69806.99], scale="tt")
    assert body_positions(t, "moon", ephemeris="erfa").vectors["moon"].shape == (2, 3)
    for mjd in (33281.99, 69807):
        with pytest.raises(ValueError, match="1950"):
            body_positions(
                Epoch.from_mjd([59000, mjd], scale="tt"), "sun", ephemeris="erfa"
            )
