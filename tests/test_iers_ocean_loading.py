"""Station loading checks against HARDISP and the harmonic definition."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.earth import OceanLoadingDisplacement, iers2010_ocean_loading
from thegeodesy.referencing import Epoch, Interval

_WAVES = "M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa".split()
_START = Epoch.from_iso("2009-06-25T01:10:45", scale="utc")

# Published HARDISP test data, IERS 2010 v1.3.0 package, Chapter 7.
# CSR4.0 coefficients from H. G. Scherneck, Onsala Space Observatory,
# 25 June 2009, without geocentre motion. See LICENSE-IERS and
# https://iers-conventions.obspm.fr/chapter7.php
# Amplitudes in 10 micrometres, lags in degrees, rows R W S.
# Expected hourly outputs in micrometres, columns R S W.
# fmt: off
_ONSALA = (
    [
        [352, 123, 80, 32, 187, 112, 63, 3, 82, 44, 37],
        [144, 35, 35, 8, 53, 49, 18, 9, 12, 5, 6],
        [86, 23, 23, 6, 29, 28, 10, 7, 4, 2, 1],
    ],
    [
        [-64.7, -52.0, -96.2, -55.2, -58.8, -151.4, -65.6, -138.1, 8.4, 5.2, 2.1],
        [85.5, 114.5, 56.5, 113.6, 99.4, 19.1, 94.1, -10.4, -167.4, -170.0, -177.7],
        [109.5, 147.0, 92.7, 148.8, 50.5, -55.1, 36.4, -170.4, -15.0, 2.3, 5.2],
    ],
    [
        [3094, -1538, -895],
        [1812, -950, -193],
        [218, -248, 421],
        [-1104, 404, 741],
        [-1668, 863, 646],
        [-1209, 1042, 137],
        [235, 926, -667],
        [2337, 580, -1555],
        [4554, 125, -2278],
        [6271, -291, -2615],
        [6955, -537, -2430],
        [6299, -526, -1706],
        [4305, -244, -559],
        [1294, 245, 793],
        [-2163, 819, 2075],
        [-5375, 1326, 3024],
        [-7695, 1622, 3448],
        [-8669, 1610, 3272],
        [-8143, 1262, 2557],
        [-6290, 633, 1477],
        [-3566, -155, 282],
        [-593, -941, -766],
        [1992, -1561, -1457],
        [3689, -1889, -1680],
    ],
)
_REYKJAVIK = (
    [
        [2359, 1481, 448, 419, 273, 33, 88, 5, 81, 34, 34],
        [514, 280, 89, 78, 106, 74, 35, 18, 4, 1, 3],
        [209, 77, 51, 21, 151, 66, 47, 19, 14, 8, 6],
    ],
    [
        [78.5, 102.3, 76.3, 104.1, -52.0, -160.4, -52.6, -128.0, -174.8, -175.7, -178.1],
        [54.2, 93.8, 38.9, 96.9, 2.3, -12.5, 3.1, -31.6, -144.4, -122.6, -173.5],
        [156.2, -167.1, 141.9, -164.9, 155.9, 178.7, 155.6, -168.5, 177.7, 178.7, 179.7],
    ],
    [
        [-5940, -1245, -278],
        [13516, -1086, 3212],
        [29599, -353, 5483],
        [38468, 699, 5997],
        [38098, 1721, 4690],
        [28780, 2363, 1974],
        [13016, 2371, -1369],
        [-5124, 1653, -4390],
        [-21047, 310, -6225],
        [-30799, -1383, -6313],
        [-32056, -3048, -4549],
        [-24698, -4288, -1314],
        [-10814, -4794, 2623],
        [5849, -4416, 6291],
        [20857, -3208, 8766],
        [30226, -1413, 9402],
        [31437, 594, 7996],
        [24079, 2389, 4844],
        [9945, 3606, 663],
        [-7426, 4022, -3581],
        [-23652, 3601, -6911],
        [-34618, 2505, -8585],
        [-37515, 1044, -8270],
        [-31544, -402, -6125],
    ],
)
# fmt: on


def _load(epochs=_START, station=_ONSALA, **changes):
    a, lags, _ = station
    inputs = dict(
        amplitudes=np.asarray(a) * 10 * u.um,
        lags=lags * u.deg,
        waves=_WAVES,
        geocentre=False,
        already_applied=False,
    )
    return iers2010_ocean_loading(epochs, **(inputs | changes))


def _rws(load):
    return np.stack(
        [v.m_as(u.m) for v in (load.radial, load.west, load.south)], axis=-1
    )


@pytest.mark.parametrize(
    "station, first",
    [
        (_ONSALA, [0.003094082001065, -0.000895359395348, -0.001538299552878]),
        (_REYKJAVIK, [-0.005939562437072, -0.000278142906017, -0.001244726159894]),
    ],
    ids=["Onsala", "Reykjavik"],
)
def test_hardisp(station, first):
    times = _START + Interval(np.arange(24) * 3600_000_000_000)
    result = _load(times, station)
    assert isinstance(result, OceanLoadingDisplacement)
    assert result.epochs is times
    assert result.geocentre is False
    assert result.waves == tuple(name.upper() for name in _WAVES)
    assert result.amplitudes.units == u.m
    assert result.lags.units == u.rad
    rws = _rws(result)
    assert rws.shape == (24, 3)
    # 0.5 micrometre output rounding plus 0.05 for the single-precision
    # recurrence and interpolation over these 24 hourly samples.
    assert_allclose(rws[:, [0, 2, 1]], np.array(station[2]) * 1e-6, rtol=0, atol=5.5e-7)
    # Separately solve the interpolating polynomials from continuity
    # constraints and sum the Delaunay cosines directly at the first
    # epoch. Allow 10 pm for rounded TDFRPH vs ERFA angle coefficients.
    assert_allclose(rws[0], first, rtol=0, atol=1e-11)


def test_constant_admittances_on_leap_day():
    # Excite one band per axis. At every supplied knot A/abs(H) = 0.01.
    # With zero lags the reference is just the signed-height sum of
    # cos, -sin and -cos respectively. No spline calculation is needed.
    a = np.zeros((3, 11))
    a[0, :4] = [6.32208, 2.94107, 1.21046, 0.79915]
    a[1, 4:8] = [3.68645, 2.62232, 1.21995, 0.50208]
    a[2, 8:] = [0.66607, 0.35184, 0.30988]
    utc = Epoch.from_iso("2016-12-31T12:01:45", scale="utc")
    # UTC clock seconds / 86400 and TT-UTC = 68.184 s. A quasi-JD
    # fraction or an early leap step changes this prediction.
    expected = [0.006452514620524, -0.005591300722523, -0.000387947548362]
    for scale in ("utc", "tt", "tai"):
        result = _load(
            utc.to_scale(scale), amplitudes=a * u.mm, lags=np.zeros_like(a) * u.deg
        )
        assert_allclose(_rws(result), expected, rtol=0, atol=1e-12)


def test_rotation_uses_signed_components_in_common_units():
    result = _load()
    r, w, s = _rws(result)
    result.radial.ito("mm")
    result.west.ito("km")
    result.south.ito("cm")
    # At longitude 90 east the local west axis is +X, south is -Z
    # on the equator and radial is +Y.
    xyz = result.xyz(0 * u.deg, 90 * u.deg)
    assert xyz.units == u.m
    assert_allclose(xyz.magnitude, [w, r, -s], rtol=1e-15, atol=0)
    with pytest.raises(ValueError, match="scalar"):
        result.xyz([0] * u.deg, 0 * u.deg)


def test_epoch_order_and_lag_sign():
    times = Epoch.from_iso(
        [["2018-06-01", "1980-06-01"], ["2009-06-25", "2018-06-01"]], scale="utc"
    )
    result = _load(times, geocentre=True)
    assert result.geocentre is True
    assert_array_equal(_rws(result)[0, 0], _rws(result)[1, 1])
    # A half turn reverses every response, including the inferred waves.
    # Compare reordered columns in alternate units to separate scalar calls.
    reversed_lag = _load(
        times,
        waves=result.waves[::-1],
        amplitudes=result.amplitudes[:, ::-1].to("km"),
        lags=result.lags[:, ::-1] + np.pi * u.rad,
    )
    for i in np.ndindex(times.shape):
        single = _rws(_load(times[i]))
        assert_allclose(_rws(result)[i], single, rtol=0, atol=1e-16)
        assert_allclose(_rws(reversed_lag)[i], -single, rtol=0, atol=1e-16)


def test_zero_signal_across_blocks():
    times = _START + Interval(np.arange(1025) * 10**9)
    result = _load(times, amplitudes=np.zeros((3, 11)) * u.m)
    assert_array_equal(_rws(result), np.zeros((1025, 3)))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"waves": _WAVES[:-1]}, "eleven"),
        ({"waves": [*_WAVES[:-1], "m2"]}, "eleven"),
        ({"waves": [*_WAVES[:-1], "S1"]}, "eleven"),
        ({"geocentre": None}, "geocentre"),
        ({"already_applied": True}, "already_applied"),
        ({"already_applied": None}, "already_applied"),
        ({"lags": np.zeros((3, 11)) * u.dimensionless}, "angle"),
        ({"lags": np.zeros((11, 3)) * u.deg}, "BLQ"),
        ({"amplitudes": np.zeros((3, 11)) * u.uGal}, "convert"),
        ({"amplitudes": np.ones((3, 11)) * -1 * u.m}, "non-negative"),
        ({"amplitudes": np.ones((3, 11)) * 1j * u.m}, "real"),
        ({"amplitudes": np.full((3, 11), np.inf) * u.m}, "finite"),
        ({"lags": u.Quantity(np.ma.masked_all((3, 11)), u.deg)}, "masked"),
        ({"epochs": Epoch.from_iso("1971-01-01", scale="utc")}, "1972"),
        ({"epochs": Epoch.from_iso("2016-12-31T23:59:60", scale="utc")}, "leap-second"),
        ({"epochs": Epoch.from_mjd([], scale="tt")}, "non-empty"),
    ],
)
def test_reject_invalid(changes, message):
    with pytest.raises(ValueError, match=message):
        _load(**changes)
