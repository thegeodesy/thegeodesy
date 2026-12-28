"""Length and sampling controls independent of numerical geodesics."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, GeodesicPath
from thegeodesy.metrology import Quantity

SPHERE = Ellipsoid("sphere", "Earth", 6371 * u.km, 0)
DEGREE = 6371 * np.pi / 180 * u.km


def test_right_turn_repeated_station_and_reversal():
    # An equatorial crossing followed by a meridian. Every degree of
    # either great circle has the same length to floating-point roundoff.
    lat = [0, 0, 0, 3] * u.deg
    lon = [179, -179, -179, -179] * u.deg
    path = GeodesicPath(lat, lon, ellipsoid=SPHERE)
    assert_allclose(
        path.legs.distance.magnitude, np.array([2, 0, 3]) * DEGREE.m_as(u.m), rtol=2e-15
    )
    assert_allclose(path.legs.azimuth.m_as(u.deg), [90, np.nan, 0], atol=1e-12, rtol=0)
    assert_allclose(
        path.cumulative_distance.m_as(u.km),
        np.array([0, 2, 2, 5]) * DEGREE.magnitude,
        rtol=2e-15,
    )
    middle = path.subdivide(1)
    assert_allclose(
        middle.latitude.m_as(u.deg), [0, 0, 0, 0, 0, 1.5, 3], atol=1e-13, rtol=0
    )
    assert_allclose(
        middle.longitude.m_as(u.deg) % 360,
        [179, 180, 181, 181, 181, 181, 181],
        atol=1e-13,
        rtol=0,
    )
    rev = GeodesicPath(lat[::-1], lon[::-1], ellipsoid=SPHERE)
    assert_allclose(rev.length.magnitude, path.length.magnitude, rtol=1e-15)
    points = rev.sample(np.array([[3.5, 1], [2, 1]]) * DEGREE)
    assert_allclose(points.latitude.m_as(u.deg), [[0, 2], [1, 2]], atol=1e-13, rtol=0)
    assert_allclose(
        points.longitude.m_as(u.deg), [[-179.5, -179], [-179, -179]], atol=1e-13, rtol=0
    )


def test_polar_and_stationary_traversals():
    path = GeodesicPath([90, 90, 90] * u.deg, [0, 110, 270] * u.deg, ellipsoid=SPHERE)
    assert path.length.m_as(u.m) == 0
    assert_allclose(path.sample(0 * u.km).longitude.m_as(u.deg), -90)
    assert_allclose(path.subdivide(1).longitude.m_as(u.deg), [0, 0, 110, 110, -90])
    assert_allclose(path.subdivide(0).longitude.m_as(u.deg), [0, 110, -90])


def test_oblique_leg_endpoint_units_and_immutable_inputs():
    lat = [0, 45] * u.deg
    path = GeodesicPath(lat, [0, 90] * u.deg, ellipsoid=SPHERE)
    lat.magnitude[:] = 0
    path.legs.distance.magnitude[:] = 0
    assert_allclose(path.sample(path.length.to(u.km)).latitude.m_as(u.deg), 45)
    # Great-circle midpoint is the normalised sum of the unit vectors.
    mid = path.sample(path.length / 2)
    assert_allclose(mid.latitude.m_as(u.deg), 30, rtol=2e-15)
    assert_allclose(mid.longitude.m_as(u.rad), np.arctan(1 / np.sqrt(2)), rtol=2e-15)


def test_reject_extrapolation_uncertainty_and_unpaired_vertices():
    path = GeodesicPath([0, 0] * u.deg, [1, 2] * u.deg, ellipsoid=SPHERE)
    for value in (
        -1 * u.mm,
        path.length + 1 * u.mm,
        [] * u.m,
        Quantity(0 * u.m),
        [1] * u.s,
    ):
        with pytest.raises((ValueError, TypeError)):
            path.sample(value)
    for n in (-1, True, 1.2):
        with pytest.raises(ValueError, match="count"):
            path.subdivide(n)
    for lon in ([1], [1, 2, 3]):
        with pytest.raises(ValueError, match="vertices"):
            GeodesicPath([0, 0] * u.deg, lon * u.deg, ellipsoid=SPHERE)


def test_polar_meridian_on_an_interior_vertex_in_kilometres():
    ell = Ellipsoid("WGS84", "Earth", 6378137 * u.m, 1 / 298.257223563)
    path = GeodesicPath(
        [-65, 90, 90, -12] * u.deg, [0, 0, 133, 170] * u.deg, ellipsoid=ell
    )
    vertices = path.sample(path.cumulative_distance.to(u.km))
    assert_allclose(
        vertices.longitude.m_as(u.deg), [0, 133, 133, 170], atol=1e-13, rtol=0
    )
