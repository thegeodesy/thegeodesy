"""Control Somigliana and the confocal gradient independently of their implementation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import (
    GRS80,
    LevelEllipsoid,
    clairaut_gravity,
    normal_field,
    surface_gravity,
    zonal_potential,
)

ACC = u.m / u.s**2
POT = u.m**2 / u.s**2


def test_confocal_gradient_against_external_harmonics():
    # 65 decimal digit expansion of GM/r through degree 40 plus centrifugal
    # potential. Differentiate with respect to Cartesian x,z at longitude 0.
    # Geodetic (degrees, m): (38, 6000), (-57, 2000), (45, -250).
    beta = [0.6615964399054602, -0.9933025823607528, 0.7837189445837497] * u.rad
    axes = [6362764.844116125, 6358754.31166461, 6356501.893259541] * u.m
    lat = [0.6599721651209729, -0.9917663722468917, 0.7820396128418293] * u.rad
    radii = [6376073.55226968, 6365133.207527421, 6367239.545221415] * u.m
    g = [9.781438915074778, 9.810588737080696, 9.806970647422348]
    potential = [62578116.770549655, 62617233.50703594, 62639312.49627547]

    result = normal_field(beta, axes.to(u.km))

    # Allow input rounding and the combined binary64 operations.
    assert_allclose(result.gravity.m_as(ACC), g, atol=2e-14, rtol=0)
    assert_allclose(result.gravity_potential.m_as(POT), potential, atol=4e-8, rtol=0)
    for centrifugal, expected in [
        (True, result.gravity_potential),
        (False, result.gravitational_potential),
    ]:
        actual = zonal_potential(lat, radii, degree=40, centrifugal=centrifugal)
        assert_allclose(actual.m_as(POT), expected.m_as(POT), atol=5e-8, rtol=0)


def test_level_surface_and_symmetry():
    phi = np.linspace(-np.pi / 2, np.pi / 2, 181)
    beta = np.arctan2((1 - GRS80.surface.flattening) * np.sin(phi), np.cos(phi))
    result = normal_field(beta * u.rad, GRS80.b)
    g = surface_gravity(phi * u.rad).m_as(ACC)

    assert_allclose(
        g[[0, 90, 135]],
        [9.832186368519574, 9.780326771534893, 9.806199202522771],
        rtol=2e-15,
    )
    assert_allclose(result.gravity.m_as(ACC), g, rtol=2e-15)
    assert_allclose(
        result.gravity_potential.m_as(POT), 62636860.85004612, atol=4e-8, rtol=0
    )
    assert_allclose(g, g[::-1], rtol=1e-15)
    assert_allclose(GRS80.mean_gravity.m_as(ACC), 9.797644656, atol=5e-10, rtol=0)


def test_named_approximations_and_units():
    phi = np.arange(-90, 91) * u.deg
    model = clairaut_gravity(phi, model=GRS80)
    assert_allclose(model.m_as(ACC), surface_gravity(phi).m_as(ACC), atol=5e-7, rtol=0)
    assert_allclose(
        clairaut_gravity(phi, model="1980").m_as(u.mGal),
        model.m_as(u.mGal),
        atol=0.1,
        rtol=0,
    )
    delta = clairaut_gravity(0 * u.rad, model="1930_14mGal") - clairaut_gravity(
        0 * u.rad, model="1930"
    )
    assert_allclose(delta.m_as(u.mGal), -14, atol=2e-10, rtol=0)


def test_nonrotating_sphere():
    sphere = LevelEllipsoid(
        Ellipsoid("sphere", "test", 1 * u.km, 0), 2e6 * u.m**3 / u.s**2, 0 * u.rad / u.s
    )
    r = [1, 2] * u.km
    p = normal_field(20 * u.deg, r, field=sphere)
    assert_allclose(p.gravity.m_as(ACC), [2, 0.5], rtol=1e-15)
    assert_allclose(p.gravity_potential.m_as(POT), [2000, 1000], rtol=1e-15)
    assert_allclose(
        zonal_potential(0 * u.rad, r, field=sphere, degree=0).m_as(POT), [2000, 1000]
    )
    assert sphere.mean_gravity == 2 * ACC


def test_invalid_coordinates_and_degrees():
    for phi in [91 * u.deg, np.nan * u.rad, 0.2 * u.dimensionless]:
        with pytest.raises(ValueError):
            surface_gravity(phi)
    with pytest.raises(ValueError, match="shape"):
        normal_field([1, 2] * u.deg, [1, 2, 3] * u.m)
    with pytest.raises(ValueError, match="positive"):
        normal_field(0 * u.deg, 0 * u.m)
    with pytest.raises(ValueError, match="Radius"):
        zonal_potential(1 * u.deg, 10 * u.m)
    with pytest.raises(ValueError, match="even"):
        zonal_potential(1 * u.deg, GRS80.a, degree=1)


def test_high_degree_continuation_has_finite_radial_factors():
    # At the pole the confocal axis equals the geocentric radius.
    # (a/r)^512 alone exceeds binary64. (E/r)^512 is below 1e-90.
    with np.errstate(over="raise", invalid="raise"):
        actual = zonal_potential(90 * u.deg, 900 * u.km, degree=512)
    expected = normal_field(90 * u.deg, 900 * u.km)
    assert_allclose(actual.m_as(POT), expected.gravity_potential.m_as(POT), rtol=4e-15)


def test_promote_before_angle_conversion_and_reject_masks():
    poles = u.Quantity(np.array([90, -90], dtype=np.float32), u.deg)
    assert_allclose(
        surface_gravity(poles).m_as(ACC), GRS80.polar_gravity.m_as(ACC), rtol=1e-15
    )
    with pytest.raises(ValueError, match="unmasked"):
        surface_gravity(u.Quantity(np.ma.array([30, 90], mask=[True, False]), u.deg))
    with pytest.raises(ValueError, match="numerical"):
        surface_gravity(u.Quantity(np.array([True]), u.rad))
