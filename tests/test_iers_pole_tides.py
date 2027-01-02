"""Offline pole tide tests for the published and revised IERS reference poles."""

import gzip
from hashlib import sha256

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data import IERSTable, OceanPoleGrid
from thegeodesy.earth import (
    PoleTideDisplacement,
    iers2010_ocean_pole_tide,
    iers2010_solid_pole_tide,
)
from thegeodesy.referencing import EarthOrientation, Epoch, Interval

_J2000 = Epoch(2451545, scale="tt")
_XY = (0.155974 * u.arcsec, 0.546346 * u.arcsec)
# Each absolute pair produces m1 = +0.1, m2 = -0.2 arcseconds at J2000.
_WOBBLE_CASES = [
    {},
    dict(pole_model="secular-2018", pole=(155 * u.mas, 520.5 * u.mas)),
]
_COEFFICIENTS = np.array([0.2 + 0.3j, -0.05 + 0.1j, 0.02 - 0.07j])
# Roundoff of rotations and independent scale calculations at cm amplitudes.
_METRES = dict(atol=1e-16, rtol=0, equal_nan=False)


def _at(function=iers2010_solid_pole_tide, **changes):
    args = dict(
        latitude=30 * u.deg,
        longitude=60 * u.deg,
        epochs=_J2000,
        pole=_XY,
        already_applied=False,
    )
    if function is iers2010_ocean_pole_tide:
        args["coefficients"] = _COEFFICIENTS
    return function(**(args | changes))


def _local(tide):
    return np.stack([v.m_as(u.m) for v in (tide.radial, tide.north, tide.east)], -1)


def test_mean_pole_table_and_software():
    # Decimal evaluation of Table 7.7 at 1976, 2000, 2002.1 and 2020.
    years = np.array([-24, 0, 2.1, 20])
    times = Epoch(2451545, years * 365.25, scale="tt")
    pole = (np.zeros(4) * u.arcsec,) * 2
    tide = _at(epochs=times, pole=pole)
    expected = [
        [21.149904, 254.148752],
        [55.974, 346.346],
        [60.682092564, 349.622602112],
        [175.795, 346.317],
    ]
    assert_allclose(tide.mean_pole.m_as(u.mas), expected, atol=2e-13, rtol=0)
    assert_array_equal(tide.extrapolated, [False, False, False, True])

    # Case 3 in IERS_CMP_2015.F. Its single-precision year offset
    # rounds 2.1 down by 9.54e-8 years. Allow 0.31 nanoarcsecond.
    assert_allclose(
        tide.mean_pole[2].m_as(u.arcsec),
        [0.060682092265175826, 0.34962260201001832],
        atol=3.1e-10,
        rtol=0,
    )


@pytest.mark.parametrize("scale", ["tt", "utc", "tai"])
def test_adjacent_nanoseconds_at_both_joins(scale):
    start = Epoch(2442779, scale="tt")
    _at(epochs=start.to_scale(scale))
    with pytest.raises(ValueError, match="1976"):
        _at(epochs=(start + Interval(-1)).to_scale(scale))

    join = Epoch(2455197.5, scale="tt")
    times = (join + Interval([-1, 0, 1])).to_scale(scale)
    tide = _at(epochs=times, pole=(np.zeros(3) * u.rad,) * 2)
    # Printed y branches differ by 0.001 mas. At equality follow the
    # linear branch of IERS_CMP_2015, without rounding dates to float32.
    assert_allclose(
        tide.mean_pole.m_as(u.mas)[:, 1],
        [352.605, 352.604, 352.604],
        atol=2e-13,
        rtol=0,
    )
    assert_array_equal(tide.extrapolated, [False, False, True])


def test_secular_pole_coordinates_and_fit_years():
    # Decimal evaluation of Eq. (21) at J1900, J2000, J2010, J2018 and J2026.
    epochs = Epoch(2451545, np.array([-100, 0, 10, 18, 26]) * 365.25, scale="tt")
    x = np.array([-112.7, 55, 71.77, 85.186, 98.602]) * u.mas
    y = np.array([-25.5, 320.5, 355.1, 382.78, 410.46]) * u.mas
    for function in (iers2010_solid_pole_tide, iers2010_ocean_pole_tide):
        result = _at(function, epochs=epochs, pole=(x, y), pole_model="secular-2018")
        # Four rounding units at the largest coordinate, including unit conversion.
        assert_allclose(
            result.reference_pole.m_as(u.mas),
            np.column_stack((x.magnitude, y.magnitude)),
            atol=2e-13,
            rtol=0,
        )
        assert_array_equal(result.extrapolated, [False, False, False, True, True])
        assert_allclose(_local(result), 0, **_METRES)


@pytest.mark.parametrize(
    "jd,scale",
    [
        (2415020, "tt"),
        (2415020, "tai"),
        (2458119.5, "tt"),
        (2458119.5, "tai"),
        (2458119.5, "utc"),
    ],
)
def test_secular_fit_limits_at_nanosecond_resolution(jd, scale):
    times = (Epoch(jd, scale="tt") + Interval([-1, 0, 1])).to_scale(scale)
    tide = _at(epochs=times, pole=(np.zeros(3) * u.rad,) * 2, pole_model="secular-2018")
    expected = [True, False, False] if jd == 2415020 else [False, True, True]
    assert_array_equal(tide.extrapolated, expected)


@pytest.mark.parametrize(
    "function", [iers2010_solid_pole_tide, iers2010_ocean_pole_tide]
)
def test_reference_choice_preserves_default_and_observations(function):
    default = _at(function)
    revised = _at(function, pole_model="secular-2018")
    explicit = _at(function, pole_model="mean-2010")

    assert default.pole_model == explicit.pole_model == "mean-2010"
    assert default.edition == explicit.edition == PoleTideDisplacement.edition
    assert revised.pole_model == "secular-2018"
    assert "2018-02-01" in revised.edition
    for value in (default, revised, explicit):
        assert isinstance(value, PoleTideDisplacement)
        assert value.mean_pole is value.reference_pole
        assert_array_equal(value.polar_motion.magnitude, default.polar_motion.magnitude)
    assert_array_equal(default.xyz.magnitude, explicit.xyz.magnitude)
    assert_array_equal(_at(function).xyz.magnitude, default.xyz.magnitude)
    assert_allclose(revised.wobble.m_as(u.mas), [100.974, -225.846], atol=2e-13, rtol=0)


@pytest.mark.parametrize("options", _WOBBLE_CASES)
def test_solid_xyz_from_cartesian_potential(options):
    # For unit station vector p, z=p[2], w=(m1,m2,0), let f=z*(p.w).
    # Eq. 7.22 gives -66 f radially and -9 times its surface gradient
    # tangentially in mm. This avoids colatitude and local rotations.
    tide = _at(**options)
    assert isinstance(tide, PoleTideDisplacement)
    assert tide.coefficients is None and tide.pole is None
    assert_allclose(tide.wobble.m_as(u.arcsec), [0.1, -0.2], atol=1e-16, rtol=0)
    p = np.array([np.sqrt(3) / 4, 0.75, 0.5])
    w = np.array([0.1, -0.2, 0])
    f = p[2] * (p @ w)
    grad = p[2] * w + np.array([0, 0, p @ w]) - 2 * f * p
    assert_allclose(tide.xyz.m_as(u.m), (-66 * f * p - 9 * grad) / 1000, **_METRES)
    assert_allclose(tide.radial.m_as(u.m), -0.066 * f, **_METRES)

    # Check positive north and east signs separately.
    equator = _at(latitude=0 * u.rad, longitude=90 * u.deg, **options)
    assert_allclose(_local(equator), [0, 0.0018, 0], **_METRES)
    meridian = _at(latitude=30 * u.deg, longitude=0 * u.deg, **options)
    assert_allclose(meridian.east.m_as(u.m), 0.0009, **_METRES)


@pytest.mark.parametrize("sign", [-1, 1])
def test_solid_at_poles_is_independent_of_meridian_in_xyz(sign):
    for meridian in (0, 37, 270):
        tide = _at(latitude=sign * 100 * u.gradian, longitude=meridian * u.deg)
        assert tide.radial.magnitude == 0
        assert_allclose(
            tide.xyz.m_as(u.m), sign * np.array([-0.0009, 0.0018, 0]), **_METRES
        )


@pytest.mark.parametrize("options", _WOBBLE_CASES)
def test_ocean_independent_complex_product_and_rotation(options):
    tide = _at(
        iers2010_ocean_pole_tide, latitude=0 * u.deg, longitude=-90 * u.deg, **options
    )
    # K in m/rad from decimal evaluation of Tables 1.1-2 and Eq. 7.29.
    # Test both quadratures. The older example uses a different K.
    scale = 5340.428562229680 * np.pi / 648000
    expected = scale * ((0.1 + 0.2j) * (0.687 + 0.0036j) * _COEFFICIENTS).real
    assert_allclose(_local(tide), expected, **_METRES)
    assert tide.grid_sha256 is None
    tide.radial.ito(u.mm)
    tide.east.ito(u.km)
    r, n, e = expected
    assert_allclose(tide.xyz.m_as(u.m), [e, -r, n], **_METRES)


@pytest.mark.parametrize(
    "function", [iers2010_solid_pole_tide, iers2010_ocean_pole_tide]
)
def test_motion_relative_to_mean(function):
    mean = (0.055974 * u.arcsec, 0.346346 * u.arcsec)
    assert_allclose(_local(_at(function, pole=mean)), 0, **_METRES)
    reverse = (-44.026 * u.mas, 146.346 * u.mas)
    assert_allclose(
        _at(function, pole=reverse).xyz.magnitude,
        -_at(function).xyz.magnitude,
        **_METRES,
    )


def _orientation(component="pole", start=57753):
    flags = ["B"] * 3
    table = IERSTable(
        "IERS B",
        "synthetic",
        "0" * 64,
        [start, start + 1, start + 2],
        [0.05, 0.09, 0.11],
        [0.32, 0.36, 0.33],
        [-0.4, 0.6, 0.6],
        flags,
        flags,
    )
    return EarthOrientation(table, component=component)


@pytest.mark.parametrize(
    "function", [iers2010_solid_pole_tide, iers2010_ocean_pole_tide]
)
@pytest.mark.parametrize("model", ["mean-2010", "secular-2018"])
def test_interpolated_series_including_leap_second(function, model):
    # The last second of 2016 lies 86400/86401 through the UTC day.
    times = Epoch.from_iso(
        [
            ["2017-01-01T12:00:00", "2016-12-31T23:59:60", "2017-01-01"],
            ["2016-12-31", "2017-01-01", "2016-12-31T23:59:60"],
        ],
        scale="utc",
    )
    grid = _orientation()
    result = _at(function, epochs=times.to_scale("tt"), pole=grid, pole_model=model)
    assert result.pole is grid
    assert result.xyz.shape == (2, 3, 3)
    leap = [0.09 - 0.04 / 86401, 0.36 - 0.04 / 86401]
    pairs = np.array(
        [[[0.1, 0.345], leap, [0.09, 0.36]], [[0.05, 0.32], [0.09, 0.36], leap]]
    )
    assert_allclose(result.polar_motion.m_as(u.arcsec), pairs, atol=2e-16, rtol=0)
    for i in np.ndindex(times.shape):
        point = _at(
            function, epochs=times[i], pole=tuple(pairs[i] * u.arcsec), pole_model=model
        )
        assert_allclose(result.xyz[i].m_as(u.m), point.xyz.m_as(u.m), **_METRES)


@pytest.mark.parametrize("scale", ["tai", "tt"])
@pytest.mark.parametrize(
    "function", [iers2010_solid_pole_tide, iers2010_ocean_pole_tide]
)
def test_fractional_utc_step_at_grid_endpoints(function, scale):
    # A positive 0.1 s step coincides with a nonzero UTC rate on 1 November 1963.
    midnight = Epoch.from_mjd(38334, scale="utc").to_scale(scale)
    before = _orientation(start=38332)
    after = _orientation(start=38334)
    args = dict(pole_model="secular-2018")
    previous = midnight + Interval(-1)
    following = midnight + Interval([0, 1])

    _at(function, epochs=previous, pole=before, **args)
    with pytest.raises(ValueError, match="coverage"):
        _at(function, epochs=previous, pole=after, **args)
    result = _at(function, epochs=following, pole=after, **args)
    assert_array_equal(result.polar_motion[0].m_as(u.arcsec), [0.05, 0.32])
    for epoch in (following[0], following[1]):
        with pytest.raises(ValueError, match="coverage"):
            _at(function, epochs=epoch, pole=before, **args)

    # A directly supplied civil label still belongs to its own UTC day.
    last = Epoch(2438334, 0.5 - 1e-9 / 86400, scale="utc")
    _at(function, epochs=last, pole=before, **args)
    with pytest.raises(ValueError, match="coverage"):
        _at(function, epochs=last, pole=after, **args)


@pytest.fixture(scope="module")
def synthetic_grid(tmp_path_factory):
    # Preserve the dimensions and column order, with just four nonzero
    # nodes straddling the longitude seam. Use a separate fixture digest.
    rows = [b"0 0 0 0 0 0 0 0\n"] * (360 * 720)
    for index, factor in [(0, 1), (719, 2), (720, 3), (1439, 5)]:
        row, col = divmod(index, 720)
        values = " ".join(str(factor * i) for i in range(1, 7))
        rows[index] = f"{col / 2 + 0.25} {row / 2 - 89.75} {values}\n".encode()
    payload = b"synthetic\n" * 14 + b"".join(rows)

    class SyntheticGrid(OceanPoleGrid):
        source_sha256 = sha256(payload).hexdigest()

    path = tmp_path_factory.mktemp("grids") / "test.gz"
    path.write_bytes(gzip.compress(payload.replace(b"\n", b"\r\n")))
    with pytest.raises(ValueError, match="CM-corrected"):
        OceanPoleGrid(path)
    return SyntheticGrid(path)


@pytest.mark.parametrize("model", ["mean-2010", "secular-2018"])
def test_ocean_grid_seam_and_axis_order(synthetic_grid, model):
    grid = synthetic_grid
    assert grid.coefficients.shape == (360, 720, 3)
    assert not grid.coefficients.flags.writeable
    unit = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    # At -0.125 degrees, one quarter of the way from west to east,
    # and at -89.5 degrees, halfway from south to north.
    for lon in [-0.125, 359.875, 719.875]:
        result = _at(
            iers2010_ocean_pole_tide,
            latitude=-89.5 * u.deg,
            longitude=lon * u.deg,
            coefficients=grid,
            pole_model=model,
        )
        assert result.grid_sha256 == grid.source_sha256
        assert_array_equal(result.coefficients, unit * (3 * (2 + 5) + (1 + 3)) / 8)


@pytest.mark.parametrize("value", [-89.75, 89.75])
def test_grid_latitude_limit(synthetic_grid, value):
    opt = dict(longitude=0.25 * u.deg, coefficients=synthetic_grid)
    for unit in (u.deg, u.gradian):
        limit = (value * u.deg).to(unit)
        end = _at(iers2010_ocean_pole_tide, latitude=limit, **opt)
        assert_array_equal(
            end.coefficients, synthetic_grid.coefficients[0 if value < 0 else -1, 0]
        )
        outside = np.nextafter(limit.magnitude, np.copysign(np.inf, value))
        with pytest.raises(ValueError, match=r"89\.75"):
            _at(iers2010_ocean_pole_tide, latitude=outside * unit, **opt)


@pytest.mark.parametrize(
    "replacement, message",
    [
        ({"pole_model": None}, "pole_model"),
        ({"pole_model": "2018"}, "pole_model"),
        ({"pole_model": np.array(["mean-2010"])}, "pole_model"),
        ({"already_applied": True}, "already_applied"),
        ({"already_applied": 0}, "already_applied"),
        ({"pole": _orientation("ut1")}, "quality"),
        ({"pole": _orientation()}, "coverage"),
        ({"pole": (u.Quantity([0.1], u.rad), _XY[1])}, "per epoch"),
        ({"pole": (0.1 * u.dimensionless, _XY[1])}, "angle"),
        ({"pole": (0.1 * u.arcsec, np.nan * u.arcsec)}, "finite"),
        ({"pole": (u.Quantity(np.ma.masked, u.rad), _XY[1])}, "unmasked"),
        ({"latitude": 91 * u.deg}, "latitude"),
        ({"longitude": [10] * u.deg}, "scalar"),
        ({"longitude": 0 * u.m}, "angle"),
        ({"epochs": Epoch([], scale="utc")}, "Epoch"),
    ],
)
@pytest.mark.parametrize(
    "function", [iers2010_solid_pole_tide, iers2010_ocean_pole_tide]
)
def test_invalid_inputs(function, replacement, message):
    with pytest.raises(ValueError, match=message):
        _at(function, **replacement)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.array([1, 2, 3]),
        _COEFFICIENTS[:, None],
        np.ma.array(_COEFFICIENTS, mask=[0, 1, 0]),
        _COEFFICIENTS * u.m,
        np.array([0j, np.inf, 3]),
    ],
)
def test_invalid_ocean_coefficients(bad):
    with pytest.raises(ValueError, match="coefficients"):
        _at(iers2010_ocean_pole_tide, coefficients=bad)
