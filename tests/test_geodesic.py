"""Independent meridian, equatorial and great-circle controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.geometry import (
    Ellipsoid,
    direct_geodesic,
    inverse_geodesic,
    spherical_distance,
)
from thegeodesy.metrology import Quantity

ELL = Ellipsoid("WGS84", "Earth", 6378137 * u.m, 1 / 298.257223563)
SPHERE = Ellipsoid("sphere", "test", 6371 * u.km, 0)


@pytest.mark.parametrize("surface", [ELL, SPHERE])
def test_equator_both_senses_and_shape(surface):
    a = surface.semi_major_axis.m_as(u.m)
    start = np.array([[179.0, -179.0]]) * u.deg
    zero = 0 * u.rad
    inverse = inverse_geodesic(zero, start, zero, -start, ellipsoid=surface)
    # Allow a few ulps of a whole circumference for longitude wrapping.
    assert inverse.distance.shape == (1, 2)
    assert_allclose(inverse.distance.m_as(u.m), np.pi * a / 90, atol=2e-8, rtol=0)
    assert_allclose(inverse.azimuth.m_as(u.deg), [[90, -90]], atol=1e-13, rtol=0)
    assert_allclose(inverse.back_azimuth.m_as(u.deg), [[-90, 90]], atol=1e-13, rtol=0)
    end = direct_geodesic(
        zero, start, inverse.azimuth, inverse.distance.to(u.km), ellipsoid=surface
    )
    assert_allclose(end.longitude.m_as(u.deg), [[-179, 179]], atol=1e-13, rtol=0)
    assert_allclose(end.latitude.m_as(u.deg), 0, atol=1e-13, rtol=0)
    assert_allclose(end.back_azimuth.m_as(u.deg), [[-90, 90]], atol=1e-13, rtol=0)


def test_polar_meridian_and_multiple_shortest_paths():
    # Integrate the speed of the parametric ellipse independently.
    a, b = 6378137.0, 6356752.314245179
    q = quad(
        lambda t: np.hypot(a * np.sin(t), b * np.cos(t)), 0, np.pi / 2, epsrel=2e-14
    )[0]
    inv = inverse_geodesic(
        0 * u.deg, 0 * u.deg, [90, 0] * u.deg, [0, 180] * u.deg, ellipsoid=ELL
    )
    assert_allclose(inv.distance.m_as(u.m), [q, 2 * q], rtol=2e-15)
    assert_allclose(inv.azimuth.m_as(u.deg)[0], 0, atol=1e-13)
    assert np.isfinite(inv.azimuth.magnitude).all()
    # A zero-length visit at one pole, two different meridians.
    same = inverse_geodesic(
        100 * u.grad, 38 * u.deg, 5400 * u.arcmin, 22 * u.deg, ellipsoid=ELL
    )
    assert same.distance.magnitude == 0
    assert np.isnan(same.azimuth.magnitude) and np.isnan(same.back_azimuth.magnitude)


def test_oblique_great_circle_and_return_bearing():
    # Start on X, tangent halfway from north to east. A quarter
    # revolution ends in the YZ plane with the return tangent along X.
    end = direct_geodesic(
        0 * u.rad, 0 * u.rad, 45 * u.deg, 6371 * np.pi / 2 * u.km, ellipsoid=SPHERE
    )
    assert_allclose([x.m_as(u.deg) for x in end], [45, 90, -90], rtol=0, atol=1e-13)
    inv = inverse_geodesic(
        0 * u.rad, 0 * u.rad, 45 * u.deg, 90 * u.deg, ellipsoid=SPHERE
    )
    assert_allclose(inv.distance.m_as(u.km), 6371 * np.pi / 2, rtol=1e-15)
    assert_allclose(inv.azimuth.m_as(u.deg), 45, rtol=1e-15)
    assert_allclose(inv.back_azimuth.m_as(u.deg), -90, rtol=1e-15)


def test_explicit_cross_and_nearly_antipodal_short_arc():
    a = [0, 90] * u.deg
    b = [0, 180, 180 - 1e-7] * u.deg
    args = (0 * u.deg, a, 0 * u.deg, b)
    with pytest.raises(ValueError, match="shapes"):
        spherical_distance(*args)
    angles = spherical_distance(*args, pairing="cross")
    assert_allclose(
        angles.m_as(u.deg),
        [[0, 180, 180 - 1e-7], [90, 90, 90 - 1e-7]],
        atol=6e-14,
        rtol=0,
    )
    pairs = inverse_geodesic(*args, ellipsoid=SPHERE, pairing="cross")
    assert_allclose(pairs.distance.m_as(u.km), 6371 * angles.magnitude, rtol=1e-15)
    one = spherical_distance(0 * u.deg, 0 * u.deg, 0 * u.deg, [1e-9] * u.deg)
    assert one.shape == (1,)
    assert_allclose(one.m_as(u.deg), [1e-9], atol=1e-17, rtol=0)


def test_domain_and_exact_inputs():
    zero = 0 * u.deg
    for bad in (91 * u.deg, Quantity(3 * u.deg), np.nan * u.deg, 5 * u.m, 3):
        with pytest.raises((TypeError, ValueError)):
            inverse_geodesic(zero, zero, bad, zero, ellipsoid=ELL)
    with pytest.raises(ValueError, match="distance"):
        direct_geodesic(zero, zero, zero, -1 * u.m, ellipsoid=ELL)
    with pytest.raises(ValueError, match="flattening"):
        inverse_geodesic(
            zero, zero, zero, zero, ellipsoid=Ellipsoid("flat", "test", 1 * u.m, 0.02)
        )
    with pytest.raises(ValueError, match="point"):
        inverse_geodesic(zero, zero, zero, [] * u.deg, ellipsoid=ELL)


def test_zero_distance_at_pole_preserves_specified_meridian_and_tangent():
    result = direct_geodesic(
        90 * u.deg, 123 * u.deg, 45 * u.deg, 0 * u.m, ellipsoid=ELL
    )
    assert_allclose(
        [x.m_as(u.deg) for x in result], [90, 123, -135], atol=1e-13, rtol=0
    )
