"""Analytic axes, independent surface geometry and local derivatives."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

ELL = Ellipsoid("test", "Earth", 6378.137 * u.km, 1 / 298.257223563)
EPOCH = Epoch(2451545, scale="tt")
REF = dict(ellipsoid=ELL, frame="test", epoch=EPOCH)


@pytest.mark.parametrize(
    "lat,lon,h", [(0, 0, 0), (45, 137, -50), (-78, -179, 800), (89.99, 360, 35786000)]
)
def test_normal_to_ellipsoid_and_round_trip(lat, lon, h):
    point = Position.from_geodetic(lat * u.deg, lon * u.deg, h * u.m, **REF)
    phi, lam = np.deg2rad([lat, lon])
    normal = np.array(
        [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]
    )
    # The gradient of x²/a² + y²/a² + z²/b² is parallel to the normal.
    axes = np.array([6378137, 6378137, 6378137 * (1 - ELL.flattening)])
    expected = axes**2 * normal / np.linalg.norm(axes * normal) + h * normal

    # Allow 16 binary64 rounding units on the physical radius.
    tol = 16 * np.spacing(np.linalg.norm(expected))
    assert_allclose(point.xyz.nominal.magnitude, expected, rtol=0, atol=tol)
    reverse = point.geodetic
    assert_allclose(reverse.latitude.nominal.m_as(u.rad), phi, rtol=0, atol=3e-15)
    assert_allclose(reverse.height.nominal.m_as(u.m), h, rtol=0, atol=tol)
    spherical = point.spherical
    assert_allclose(
        spherical.radius.nominal.m_as(u.m), np.linalg.norm(expected), rtol=0, atol=tol
    )
    assert_allclose(
        spherical.longitude.nominal.m_as(u.rad),
        np.arctan2(expected[1], expected[0]),
        atol=3e-15,
        rtol=0,
    )
    other = Position.from_spherical(*spherical, **REF)
    assert_allclose(other.xyz.nominal.magnitude, expected, rtol=0, atol=tol)
    assert other.epoch == EPOCH and other.frame == "test" and other.ellipsoid == ELL


def test_equatorial_sensitivities_and_common_source():
    length = Quantity(2 * u.m, uncertainty=0.25)
    angle = Quantity(0 * u.deg, uncertainty=1e-5)
    point = Position.from_geodetic(angle, -1 * angle, length, **REF)
    a = ELL.semi_major_axis.m_as(u.m)
    m = a * (1 - ELL.eccentricity_squared)
    direction = np.array([0, -(a + 2), m + 2]) * np.deg2rad(1e-5)
    expected = np.outer(direction, direction) + np.diag([0.25**2, 0, 0])
    assert_allclose(point.xyz.covariance(point.xyz).m_as(u.m**2), expected, rtol=2e-15)
    recovered = point.geodetic
    assert_allclose(
        recovered.latitude.covariance(angle).m_as(u.deg**2), 1e-10, rtol=3e-15
    )
    assert_allclose(
        recovered.longitude.covariance(angle).m_as(u.deg**2), -1e-10, rtol=3e-15
    )
    assert (recovered.height - length).uncertainty.std.magnitude == 0


@pytest.mark.parametrize("sign", [-1, 1])
def test_polar_axis(sign):
    point = Position.from_geodetic(sign * 90 * u.deg, 28 * u.deg, 0 * u.m, **REF)
    assert_allclose(
        point.xyz.nominal.magnitude,
        [0, 0, sign * 6378137 * (1 - ELL.flattening)],
        rtol=3e-16,
    )
    assert point.spherical.longitude.nominal == 0 * u.rad
    assert point.geodetic.latitude.nominal == sign * 90 * u.deg
    with pytest.raises(ValueError, match="pole"):
        _ = Position(Quantity(point.xyz.nominal, uncertainty=1), **REF).geodetic


def test_invalid_or_ambiguous_coordinates():
    for lat in (1, 91 * u.deg, 1 * u.dimensionless, [30] * u.deg):
        with pytest.raises((TypeError, ValueError)):
            Position.from_geodetic(lat, 0 * u.deg, 1 * u.m, **REF)
    for radius in (0 * u.m, -1 * u.m, 1 * u.s):
        with pytest.raises(ValueError):
            Position.from_spherical(0 * u.rad, 1 * u.rad, radius, **REF)
    with pytest.raises(ValueError):
        Position([0, 0, 0] * u.m, **REF)
    for f in (True, -1, 1, np.nan):
        with pytest.raises(ValueError):
            Ellipsoid("surface", "body", 1 * u.m, f)


def test_high_altitude_over_flattened_body():
    surface = Ellipsoid("oblate", "test", 6378137 * u.m, 0.9)
    point = Position.from_geodetic(
        55 * u.deg, 12 * u.deg, 20_000 * u.km, **(REF | {"ellipsoid": surface})
    )
    result = point.geodetic
    assert_allclose(result.latitude.nominal.m_as(u.deg), 55, rtol=0, atol=1e-12)
    assert_allclose(result.height.nominal.m_as(u.m), 20_000_000, rtol=2e-15)


def test_near_axis_longitude_sensitivity_uses_horizontal_distance():
    # At x = y, d(longitude)/dy = 1/(2x) rad/m, even within a few
    # floating-point steps of a polar latitude.
    xyz = Quantity([1e-9, 1e-9, 6378137] * u.m, uncertainty=[0, 1e-12, 0])
    point = Position(xyz, **REF)
    for coords in (point.spherical, point.geodetic):
        assert_allclose(coords.longitude.uncertainty.std.m_as(u.rad), 5e-4, rtol=1e-15)


def test_geodetic_height_is_radius_minus_surface_on_sphere():
    sphere = Ellipsoid("sphere", "test", 6_371 * u.km, 0)
    point = Position.from_spherical(
        -35 * u.deg, 12 * u.deg, 6371550 * u.m, **(REF | {"ellipsoid": sphere})
    )
    assert_allclose(point.geodetic.height.nominal.m_as(u.m), 550, rtol=0, atol=3e-9)
