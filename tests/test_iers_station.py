"""One tide-free marker with synthetic loading, polar motion and body positions."""

import gzip
from hashlib import sha256

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import AtmosphericLoadingGrid, IERSTable
from thegeodesy.data import _atmospheric_loading as grids
from thegeodesy.earth import (
    AtmosphericLoading,
    StationDisplacement,
    iers2010_displacement,
    iers2010_station_displacement,
)
from thegeodesy.referencing import EarthOrientation, Epoch, RotationTime

_WAVES = "M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa".split()
_BLQ = np.arange(33).reshape(3, 11) * 0.1 * u.mm
_AIR = np.arange(1, 13).reshape(3, 4) * 0.1 * u.mm
_POLE = np.array([0.2 - 0.3j, 0.02 + 0.1j, -0.1 - 0.02j])
# Construct radial, east and north analytically with two 3-4-5 triangles.
_UP = np.array([0.48, -0.64, 0.6])
_EAST = np.array([0.8, 0.6, 0])
_NORTH = np.array([-0.36, 0.48, 0.8])
# Absolute roundoff in sums and rotations of sub-metre vectors.
_METRES = dict(atol=5e-16, rtol=0, equal_nan=False)


def _predict(**changes):
    args = dict(
        station=_UP * 6371 * u.km,
        epochs=Epoch(2451545, scale="tt"),
        ut1=RotationTime(2451545, -64 / 86400, 64),
        pole=(0.12 * u.arcsec, 0.35 * u.arcsec),
        frame="ITRS",
        tide_system="tide-free",
        already_applied=False,
        amplitudes=_BLQ,
        lags=np.zeros((3, 11)) * u.deg,
        waves=_WAVES,
        ocean_geocentre=True,
        atmospheric_cm=_AIR,
        ocean_pole_coefficients=_POLE,
        sun=[150e6, 0, 0] * u.km,
        moon=[0, 384400, 0] * u.km,
    )
    return iers2010_station_displacement(**(args | changes))


@pytest.mark.parametrize(
    "model, reference",
    [("mean-2010", (55.974, 346.346)), ("secular-2018", (55, 320.5))],
)
def test_five_terms_in_the_same_axes(model, reference):
    result = _predict(pole_model=model)
    assert isinstance(result, StationDisplacement)
    assert (
        result.pole_model
        == result.solid_pole.pole_model
        == result.ocean_pole.pole_model
        == model
    )
    assert result.ocean_translation is result.ocean_cmc is None

    body = iers2010_displacement(
        _UP * 6371000 * u.m,
        Epoch(2451545, scale="tt"),
        ut1=RotationTime(2451545, -64 / 86400, 64),
        frame="ITRS",
        tide_system="tide-free",
        already_applied=False,
        sun=[150e6, 0, 0] * u.km,
        moon=[0, 384400, 0] * u.km,
    )
    assert_array_equal(result.solid_earth.total.magnitude, body.total.magnitude)
    load = result.ocean_loading
    sea = (
        load.radial.magnitude * _UP
        - load.west.magnitude * _EAST
        - load.south.magnitude * _NORTH
    )
    assert_allclose(result.ocean_xyz.magnitude, sea, **_METRES)

    # In Eq. 7.19 UT1 is 64 s before noon. No station longitude enters T.
    a = np.pi - 2 * np.pi * 64 / 86400
    local = _AIR.m_as(u.m) @ [np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)]
    air = local @ [_UP, _EAST, _NORTH]
    assert_allclose(result.atmospheric_xyz.magnitude, air, **_METRES)

    # Cartesian surface gradient of -z (p.w) and the complex loading product.
    x, y = reference
    m1, m2 = (120 - x) / 1000, (y - 350) / 1000
    w = np.array([m1, m2, 0])
    f = _UP[2] * (_UP @ w)
    grad = _UP[2] * w + [0, 0, _UP @ w] - 2 * f * _UP
    solid_pole = (-66 * f * _UP - 9 * grad) / 1000
    scale = 5340.428562229680 * np.pi / 648000
    rne = scale * ((m1 - 1j * m2) * (0.687 + 0.0036j) * _POLE).real
    ocean_pole = rne @ [_UP, _NORTH, _EAST]
    assert_allclose(result.solid_pole.xyz.magnitude, solid_pole, **_METRES)
    assert_allclose(result.ocean_pole.xyz.magnitude, ocean_pole, **_METRES)

    expected = body.total.magnitude + sea + air + solid_pole + ocean_pole
    assert_allclose(result.total.magnitude, expected, **_METRES)
    # Recovering the total from coordinates at Earth radius rounds to nanometres.
    station = result.displaced_station
    assert station.units == u.m
    assert_allclose(station.magnitude - _UP * 6371000, expected, rtol=0, atol=1e-9)


def test_eleven_geocentre_waves_in_cartesian_order():
    # At J2000 TT the Delaunay polynomials in Eq. 5.43 reduce to constants.
    # UTC lags TT by 64.184 s. Form each longitude argument explicitly.
    hour = np.pi - 2 * np.pi * 64.184 / 86400
    s = np.deg2rad((335779.526232 + 450160.398036) / 3600)
    h = s - np.deg2rad(1072260.703692 / 3600)
    anomaly = np.deg2rad(485868.249036 / 3600)
    m2 = 2 * (hour + h - s)
    o1 = hour + h - 2 * s - np.pi / 2
    chi = np.array(
        [
            m2,
            2 * hour,
            m2 - anomaly,
            2 * (hour + h),
            hour + h + np.pi / 2,
            o1,
            hour - h - np.pi / 2,
            o1 - anomaly,
            2 * s,
            anomaly,
            2 * h,
        ]
    )
    pairs = np.random.default_rng(717).normal(size=(11, 3, 2))
    shift = (np.cos(chi) @ pairs[:, :, 0] + np.sin(chi) @ pairs[:, :, 1]) / 1000
    default = _predict()
    assert default.pole_model == "mean-2010"

    order = np.arange(10, -1, -1)
    crust = _predict(
        ocean_geocentre=False,
        ocean_cmc=pairs[order] * u.mm,
        waves=[_WAVES[i].lower() for i in order],
        amplitudes=_BLQ[:, order],
    )
    assert not crust.ocean_loading.geocentre
    assert_allclose(crust.ocean_translation.m_as(u.m), shift, **_METRES)
    assert_allclose(
        crust.ocean_xyz.magnitude - default.ocean_xyz.magnitude, shift, **_METRES
    )
    assert_allclose(crust.total.magnitude - default.total.magnitude, shift, **_METRES)


def test_midnight_and_quarter_days_on_ut1():
    fractions = np.array([[0, 0.25, 0.5], [0.75, 0, 0.125]])
    seconds = np.full(fractions.shape, 64.0)
    shape = (*fractions.shape, 3)
    times = Epoch(2451544.5, fractions + seconds / 86400, scale="tt")
    result = _predict(
        epochs=times,
        ut1=RotationTime(2451544.5, fractions, seconds),
        pole=(np.zeros(fractions.shape) * u.mas,) * 2,
        sun=np.broadcast_to([150e6, 0, 0], shape) * u.km,
        moon=np.broadcast_to([0, 384400, 0], shape) * u.km,
    )
    axes = np.stack([_UP, _EAST, _NORTH])
    a, b, c, d = _AIR.m_as(u.m).T @ axes
    assert_allclose(result.atmospheric_s1.magnitude[0], [a, b, -a], **_METRES)
    assert_allclose(
        result.atmospheric_s1.magnitude[1], [-b, a, (a + b) / np.sqrt(2)], **_METRES
    )
    assert_allclose(
        result.atmospheric_s2.magnitude, [[c, -c, c], [-c, c, d]], **_METRES
    )
    assert result.displaced_station.shape == shape
    expected = result.total.m_as(u.m)
    result.atmospheric_s1.ito(u.mm)
    result.ocean_loading.south.ito(u.km)
    result.solid_pole.east.ito(u.mm)
    result.solid_earth.degree2.ito(u.cm)
    assert result.total.units == u.m
    assert_allclose(result.total.magnitude, expected, **_METRES)


def _automatic(epochs, **changes):
    flags = ["B"] * 3
    table = IERSTable(
        "IERS B",
        "synthetic",
        "0" * 64,
        [57753, 57754, 57755],
        [0.1, 0.12, 0.11],
        [0.3, 0.31, 0.32],
        [-0.4, 0.6, 0.6],
        flags,
        flags,
    )
    inputs = dict(
        epochs=epochs,
        ut1=EarthOrientation(table),
        pole=EarthOrientation(table, component="pole"),
        sun=None,
        moon=None,
        ephemeris="erfa",
    )
    return _predict(**(inputs | changes))


def test_automatic_series_and_explicit_inputs_at_the_same_instants():
    dates = Epoch.from_iso(
        ["2017-01-01", "2016-12-31T23:59:59", "2017-01-01"], scale="utc"
    )
    series = _automatic(dates, pole_model="secular-2018")
    body = series.solid_earth
    assert body.pole is series.solid_pole.pole is series.ocean_pole.pole
    assert series.ocean_loading.epochs is dates
    assert_array_equal(series.solid_pole.extrapolated, [False] * 3)
    assert_array_equal(series.total.magnitude[0], series.total.magnitude[2])
    explicit = _predict(
        epochs=dates.to_scale("tt"),
        ut1=body.rotation,
        pole=tuple(series.solid_pole.polar_motion.T),
        sun=body.sun,
        moon=body.moon,
        pole_model="secular-2018",
    )
    assert_allclose(explicit.total.magnitude, series.total.magnitude, **_METRES)
    assert_allclose(
        explicit.displaced_station.magnitude,
        series.displaced_station.magnitude,
        rtol=0,
        atol=1e-9,
    )

    with pytest.raises(ValueError, match="leap-second"):
        _automatic(Epoch.from_iso("2016-12-31T23:59:60", scale="utc"))


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(ocean_geocentre=False), "ocean_cmc"),
        (dict(ocean_geocentre=1), "ocean_geocentre"),
        (dict(ocean_cmc=np.ones((11, 3, 2)) * u.m), "ocean_cmc"),
        (
            dict(ocean_geocentre=False, ocean_cmc=np.zeros((3, 11, 2)) * u.m),
            "ocean_cmc",
        ),
        (
            dict(ocean_geocentre=False, ocean_cmc=np.full((11, 3, 2), np.nan) * u.mm),
            "finite",
        ),
        (dict(atmospheric_cm=np.ones((4, 3)) * u.mm), "atmospheric"),
        (dict(atmospheric_cm=np.zeros((3, 4)) * u.hPa), "convert"),
        (dict(atmospheric_cm=u.Quantity(np.ma.masked_all((3, 4)), u.m)), "unmasked"),
        (dict(station=np.ones((2, 3)) * u.m), "station"),
        (dict(station=[0, 0, 6371] * u.km), "longitude"),
        (dict(frame="GCRS"), "ITRS"),
        (dict(tide_system="mean-tide"), "tide-free"),
        (dict(already_applied=True), "already_applied"),
        (dict(pole_model="auto"), "pole_model"),
        (dict(ocean_pole_coefficients=None), "coefficients"),
        (dict(ephemeris="erfa"), "mix"),
    ],
)
def test_invalid_combination(changes, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _predict(**changes)


@pytest.mark.parametrize("value", [1e-315 * u.nm, 1e308 * u.km])
def test_reject_out_of_range_loading_conversion(value):
    with pytest.raises(FloatingPointError):
        _predict(atmospheric_cm=np.full((3, 4), value.magnitude) * value.units)
    with pytest.raises(FloatingPointError):
        _predict(
            ocean_geocentre=False,
            ocean_cmc=np.full((11, 3, 2), value.magnitude) * value.units,
        )


@pytest.fixture(scope="module")
def air_grids(tmp_path_factory):
    # Exercise the full text layouts and checksums without external data.
    folder = tmp_path_factory.mktemp("atmosphere")
    rp = [b"0 0" + b" 0" * 12 + b"\n"] * (361 * 181)
    tu = [b"0 0" + b" 0" * 18 + b"\n"] * (180 * 360)
    for i, j, factor in [(0, 0, 1), (0, 359, 2), (1, 0, 3), (1, 359, 5)]:
        fields = " ".join(str(k * factor) for k in range(1, 13))
        rp[181 * j + i] = f"{j} {90 - i} {fields}\n".encode()
        fields = " ".join(str(k * factor) for k in range(1, 19))
        tu[360 * i + j] = f"{89.5 - i} {0.5 + j} {fields}\n".encode()
    # Disagree with the zero meridian in the redundant column.
    rp[360 * 181] = b"360 90" + b" 99" * 12 + b"\n"
    raw_rp = b"header\n" * 3 + b"".join(rp)
    raw_tu = b"".join(tu)
    first, second = folder / "ce.txt", folder / "cm.gz"
    first.write_bytes(raw_rp)
    second.write_bytes(gzip.compress(raw_tu.replace(b"\n", b"\r\n")))
    for path in (first, second):
        with pytest.raises(ValueError, match="grid"):
            AtmosphericLoadingGrid(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(grids, "_RP03", sha256(raw_rp).hexdigest())
        patch.setattr(grids, "_VIENNA", sha256(raw_tu).hexdigest())
        ce, cm = AtmosphericLoadingGrid(first), AtmosphericLoadingGrid(second)
        assert ce.source_sha256 == grids._RP03
        assert cm.source_sha256 == grids._VIENNA
    return ce, cm


@pytest.mark.parametrize("index", [0, 1])
def test_atmospheric_grid_layout_and_greenwich(air_grids, index):
    ce, cm = air_grids
    assert (ce.origin, ce.time_scale) == ("CE", "ut1")
    assert (cm.origin, cm.time_scale) == ("CM", "utc")
    grid = air_grids[index]
    assert grid.coefficients.shape == (181 - index, 360, 3, 4)
    assert not grid.coefficients.flags.writeable
    if index == 0:
        expected = np.array([[1, 2, 3, 4], [9, 10, 11, 12], [5, 6, 7, 8]])
    else:
        expected = np.array([[1, 2, 3, 4], [7, 8, 9, 10], [13, 14, 15, 16]])

    # Halfway south and one quarter of the way east across the last cell.
    x0 = index / 2
    lat = (89.5 - x0) * u.deg
    for turn in (-360, 0, 360, 720):
        sample = AtmosphericLoading(grid, lat, (x0 - 0.75 + turn) * u.deg)
        assert sample.source_sha256 == grid.source_sha256
        assert sample.longitude.m_as(u.deg) == x0 + 359.25
        assert_array_equal(
            sample.coefficients.m_as(u.mm), expected * (3 * (2 + 5) + 1 + 3) / 8
        )

    prime = AtmosphericLoading(grid, lat, 360 * u.deg)
    assert_array_equal(
        prime.coefficients.m_as(u.mm), expected * (2 if not index else 2.75)
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_atmospheric_latitude_endpoints(air_grids, sign):
    for grid, limit, offset in zip(air_grids, [90, 89.5], [0, 0.5], strict=True):
        for unit in (u.deg, u.milliradian):
            lat = (sign * limit * u.deg).to(unit)
            sample = AtmosphericLoading(grid, lat, offset * u.deg)
            assert_array_equal(
                sample.coefficients.m_as(u.mm),
                grid.coefficients[0 if sign > 0 else -1, 0],
            )
            outside = np.nextafter(lat.magnitude, sign * np.inf)
            with pytest.raises(ValueError, match="Latitude"):
                AtmosphericLoading(grid, outside * unit, offset * u.deg)


def test_atmospheric_inputs(air_grids):
    ce, cm = air_grids
    lat, lon = 89 * u.deg, 0 * u.deg
    with pytest.raises(TypeError, match="Grid"):
        AtmosphericLoading(ce.coefficients, lat, lon)
    for bad in (np.nan * u.deg, [1] * u.deg, 1 * u.m, 1 * u.dimensionless):
        with pytest.raises(ValueError):
            AtmosphericLoading(cm, lat, bad)
        with pytest.raises(ValueError):
            AtmosphericLoading(cm, bad, lon)

    native = AtmosphericLoading(ce, lat, lon)
    sample = AtmosphericLoading(cm, lat, lon)
    with pytest.raises(ValueError, match="exactly one"):
        _predict(atmospheric_loading=sample)
    with pytest.raises(ValueError, match="exactly one"):
        _predict(atmospheric_cm=None)
    with pytest.raises(TypeError, match="sample"):
        _predict(atmospheric_cm=None, atmospheric_loading=ce)
    for choice in (None, "cm", np.array(["tn36"])):
        with pytest.raises(ValueError, match="tn36"):
            _predict(
                atmospheric_cm=None,
                atmospheric_loading=native,
                atmospheric_translation=choice,
            )
    with pytest.raises(ValueError, match="Omit"):
        _predict(atmospheric_translation="tn36")
    with pytest.raises(ValueError, match="Omit"):
        _predict(
            atmospheric_cm=None,
            atmospheric_loading=sample,
            atmospheric_translation="tn36",
        )


def test_explicit_ce_translation_on_ut1(air_grids):
    native = AtmosphericLoading(air_grids[0], 90 * u.deg, 0 * u.deg)
    result = _predict(
        atmospheric_cm=None, atmospheric_loading=native, atmospheric_translation="tn36"
    )
    assert result.atmospheric_loading is native
    assert result.atmospheric_translation == "tn36"
    assert result.atmospheric_time_scale == "ut1"

    # Independently sum the native signal and the signed XYZ translation.
    # Printed TN 36 Table 7.6 transcribed by harmonic in micrometres.
    xyz = (
        np.array(
            [
                [211.88, -727.66, -12.176],
                [-768.61, -235.82, 32.243],
                [144.72, -326.91, -96.271],
                [-178.44, -158.78, 16.976],
            ]
        )
        * 1e-6
    )
    axes = np.stack((_UP, _EAST, _NORTH))
    phi = np.pi - 2 * np.pi * 64 / 86400
    for j, part in enumerate((result.atmospheric_s1, result.atmospheric_s2)):
        rows = slice(2 * j, 2 * j + 2)
        phase = (1 + j) * phi
        wave = np.array([np.cos(phase), np.sin(phase)])
        local = native.coefficients.m_as(u.m)[:, rows] @ wave
        assert_allclose(part.m_as(u.m), local @ axes + wave @ xyz[rows], **_METRES)

    direct = _predict(atmospheric_cm=result.atmospheric_cm)
    assert direct.atmospheric_loading is direct.atmospheric_translation is None
    assert direct.atmospheric_time_scale == "ut1"
    assert_array_equal(result.total.magnitude, direct.total.magnitude)


def test_vienna_uses_utc_seconds_on_leap_day(air_grids):
    station = AtmosphericLoading(air_grids[1], 89.5 * u.deg, 0.5 * u.deg)
    epochs = Epoch.from_iso(
        ["2016-12-31T06:00:00", "2016-12-31T18:00:00", "2017-01-01"], scale="utc"
    )
    a, b, c, _ = station.coefficients.m_as(u.m).T @ np.stack((_UP, _EAST, _NORTH))
    for times in (epochs, epochs.to_scale("tt")):
        series = _automatic(times, atmospheric_cm=None, atmospheric_loading=station)
        assert series.atmospheric_time_scale == "utc"
        assert series.atmospheric_translation is None
        assert_array_equal(
            series.atmospheric_cm.magnitude, station.coefficients.m_as(u.m)
        )
        assert_allclose(series.atmospheric_s1.magnitude, [b, -b, a], **_METRES)
        assert_allclose(series.atmospheric_s2.magnitude, [-c, -c, c], **_METRES)
