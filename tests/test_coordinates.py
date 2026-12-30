"""Independent meridian geometry for static coordinate arrays."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.geometry import (
    Ellipsoid,
    GeocentricCoordinates,
    GeodeticCoordinates,
    geocentric_to_geodetic,
    geodetic_to_geocentric,
)
from thegeodesy.metrology import Quantity

EARTH = Ellipsoid("WGS84", "Earth", 6378137 * u.m, 1 / 298.257223563)
OBLATE = Ellipsoid("oblate", "test", 6000 * u.km, 0.25)


@pytest.mark.parametrize("ellipsoid", [EARTH, OBLATE])
def test_normal_offsets_in_both_directions(ellipsoid):
    # Parametrise the meridian as (a cos β, b sin β). Rotating its
    # tangent outwards gives the normal, independent of ERFA.
    a, b = (x.m_as(u.m) for x in (ellipsoid.semi_major_axis, ellipsoid.semi_minor_axis))
    c, s = np.array([[3 / 5], [12 / 13]]), np.array([[-4 / 5], [5 / 13]])
    nx, nz = b * c, a * s
    norm = np.hypot(nx, nz)
    nx, nz = nx / norm, nz / norm
    h = np.array([-150.0, 6200.0, 35_786_000.0])
    rho, z = a * c + h * nx, b * s + h * nz

    phi = np.arctan2(nz, nx)
    psi = np.arctan2(z, rho)
    r = np.hypot(rho, z)
    # Cross and dot products give the signed angle from radial to normal.
    tilt = np.arctan2(rho * nz - z * nx, rho * nx + z * nz)
    lon = np.array([0.125, -0.25, 1.5]) * u.rev
    forward = geodetic_to_geocentric(
        phi * u.rad, lon, h / 1000 * u.km, ellipsoid=ellipsoid
    )
    inverse = geocentric_to_geodetic(psi * u.rad, lon, r * u.m, ellipsoid=ellipsoid)

    # Allow 16 eps for the Cartesian residual and the same again for
    # constructing the reference and resolving it into angles and lengths.
    tol = 32 * np.finfo(float).eps
    assert isinstance(forward, GeocentricCoordinates)
    assert isinstance(inverse, GeodeticCoordinates)
    for result in (forward, inverse):
        assert all(component.shape == (2, 3) for component in result)
        assert_array_equal(
            result.longitude.m_as(u.rad), np.broadcast_to(lon.m_as(u.rad), (2, 3))
        )
        assert_allclose(result.tilt.m_as(u.rad), tilt, atol=tol, rtol=0)
    assert_allclose(forward.latitude.m_as(u.rad), psi, atol=tol, rtol=0)
    assert_allclose(forward.radius.m_as(u.m), r, rtol=tol)
    assert_allclose(
        inverse.latitude.m_as(u.rad), np.broadcast_to(phi, r.shape), atol=tol, rtol=0
    )
    assert np.all(abs(inverse.height.m_as(u.m) - h) <= tol * r)


def test_equal_radii_distinct_latitudes_and_scalar_agreement():
    latitude = np.array([-60, 0, 45, 90]) * u.deg
    radius = 6400 * u.km
    lon = -1 * u.rad
    points = geocentric_to_geodetic(latitude, lon, radius, ellipsoid=EARTH)
    assert points.height[3] > points.height[0] > points.height[2] > points.height[1]
    assert points.tilt[0] < 0 * u.rad < points.tilt[2]
    for i, lat in enumerate(latitude):
        one = geocentric_to_geodetic(lat, lon, radius, ellipsoid=EARTH)
        for field, scalar in zip(points, one, strict=True):
            assert scalar.shape == ()
            assert field[i] == scalar


@pytest.mark.parametrize("f", [0.9, 1 - 2**-30])
def test_elevated_point_reproduces_cartesian_components(f):
    # At this altitude the unrefined inverse is inaccurate on an oblate
    # body. The second surface even rounds to e² = 1 in binary64.
    surface = Ellipsoid("thin", "test", 6000 * u.km, f)
    site = geocentric_to_geodetic(
        30 * u.deg, 15 * u.deg, 24000 * u.km, ellipsoid=surface
    )
    phi = site.latitude.m_as(u.rad)
    height = site.height.m_as(u.m)

    # Surface gradient parallel to (cos φ, sin φ) determines the foot.
    axes = 6e6 * np.array([1, 1 - f])
    normal = np.array([np.cos(phi), np.sin(phi)])
    foot = axes**2 * normal / np.linalg.norm(axes * normal)
    expected = 12e6 * np.array([np.sqrt(3), 1])
    assert_allclose(
        foot + height * normal, expected, atol=32 * np.spacing(24e6), rtol=0
    )


def test_large_meridian_radius_near_a_pole():
    # A one-step latitude error in binary64 at this point on the thin
    # ellipsoid moves the foot by more than 50 nm along the meridian.
    ellipsoid = Ellipsoid("thin", "test", 6000 * u.km, 0.99)
    phi = np.deg2rad(89.6)
    axes = 6e6 * np.array([1, 1 - ellipsoid.flattening])
    normal = np.array([np.cos(phi), np.sin(phi)])
    x, z = axes**2 * normal / np.linalg.norm(axes * normal)
    inverse = geocentric_to_geodetic(
        np.arctan2(z, x) * u.rad, 0 * u.deg, np.hypot(x, z) * u.m, ellipsoid=ellipsoid
    )
    assert_allclose(inverse.latitude.m_as(u.rad), phi, atol=np.spacing(phi), rtol=0)
    assert abs(inverse.height.m_as(u.m)) <= 16 * np.finfo(float).eps * axes[0]


def test_polar_meridians_and_equator():
    lat = np.array([[100.0], [-100.0], [0.0]]) * u.grad
    lon = [-35, 125] * u.deg
    forward = geodetic_to_geocentric(lat, lon, 500 * u.m, ellipsoid=OBLATE)
    assert_array_equal(forward.radius.m_as(u.m)[:, 0], [4500500, 4500500, 6000500])
    inverse = geocentric_to_geodetic(*forward[:3], ellipsoid=OBLATE)
    assert_array_equal(inverse.height.m_as(u.m), 500)
    for point in (forward, inverse):
        assert_array_equal(
            point.longitude.m_as(u.rad), np.broadcast_to(lon.m_as(u.rad), (3, 2))
        )
        assert_array_equal(point.latitude.m_as(u.rad)[:, 0], [np.pi / 2, -np.pi / 2, 0])
        assert_array_equal(point.tilt.m_as(u.rad), 0)


def test_sphere_below_surface():
    globe = Ellipsoid("sphere", "Moon", 1737 * u.km, 0)
    forward = geodetic_to_geocentric(
        -35 * u.deg, 25 * u.deg, -0.5 * u.km, ellipsoid=globe
    )
    inverse = geocentric_to_geodetic(*forward[:3], ellipsoid=globe)
    assert forward.radius == 1736500 * u.m
    assert inverse.height == -500 * u.m
    assert forward.tilt == inverse.tilt == 0 * u.rad
    assert forward.latitude == inverse.latitude == (-35 * u.deg).to(u.rad)


@pytest.mark.parametrize("convert", [geodetic_to_geocentric, geocentric_to_geodetic])
def test_coordinate_validation(convert):
    lat, lon, length = 30 * u.deg, 10 * u.deg, 6000 * u.km
    masked = u.Quantity(np.ma.array([10.0, 30.0], mask=[False, True]), u.deg)
    for invalid in (0.5, Quantity.exact(lat)):
        with pytest.raises(TypeError):
            convert(invalid, lon, length, ellipsoid=EARTH)
    for values in (
        (masked, lon, length),
        (lat, 1 * u.dimensionless, length),
        (np.nextafter(90.0, np.inf) * u.deg, lon, length),
        (lat, np.inf * u.deg, length),
        (lat, lon, 10 * u.s),
        (lat, lon, np.nan * u.m),
        (lat, lon, 1j * u.m),
        (lat, [] * u.deg, length),
        ([0, 1] * u.deg, [0, 1, 2] * u.deg, length),
    ):
        with pytest.raises(ValueError):
            convert(*values, ellipsoid=EARTH)
    with pytest.raises(TypeError):
        convert(lat, lon, length, ellipsoid=None)


def test_unique_normal_and_radius_required():
    # At the equator the first singularity is one meridian radius below
    # the surface, a (1-f)² = 3375 km for the synthetic ellipsoid.
    with pytest.raises(ValueError, match="regular"):
        geodetic_to_geocentric(0 * u.deg, 0 * u.deg, -3375 * u.km, ellipsoid=OBLATE)
    with pytest.raises(ValueError, match="regular"):
        geocentric_to_geodetic(
            [45, 0] * u.deg, 0 * u.deg, [6000, 2625] * u.km, ellipsoid=OBLATE
        )
    for radius in (0, -1):
        with pytest.raises(ValueError, match="positive radius"):
            geocentric_to_geodetic(0 * u.rad, 0 * u.rad, radius * u.m, ellipsoid=EARTH)
