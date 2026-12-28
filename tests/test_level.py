"""Independent controls for the defining surface and external coefficients."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import GRS80, GSK2011, PZ90, WGS84, LevelEllipsoid


def test_grs80_definition():
    # 65-digit root of Moritz's equation using direct atan, then rounded
    # to binary64. Allow a few ulps in derived constants.
    assert_allclose(GRS80.surface.flattening, 0.0033528106811836376, rtol=2e-15)
    assert_allclose(GRS80.b.m_as(u.m), 6356752.314140348, rtol=0, atol=2.0e-9)
    assert_allclose(GRS80.m, 0.0034497860030776742, rtol=1.0e-15)
    assert_allclose(
        GRS80.surface_potential.m_as(u.m**2 / u.s**2),
        62636860.85004612,
        rtol=0,
        atol=3.0e-8,
    )
    assert_allclose(
        [GRS80.zonal(n) for n in range(0, 10, 2)],
        [
            -1,
            0.00108263,
            -2.3709122186495067e-6,
            6.083470628388194e-9,
            -1.4268140597127648e-11,
        ],
        rtol=1.0e-14,
        atol=0,
    )


@pytest.mark.parametrize("ell", [GRS80, WGS84, GSK2011, PZ90])
def test_recover_shape_after_unit_changes(ell):
    other = LevelEllipsoid.from_j2(
        ell.surface.name,
        "Earth",
        ell.a.to(u.km),
        ell.gm.to(u.km**3 / u.s**2),
        ell.omega.to(u.deg / u.hour),
        ell.j2,
    )
    assert_allclose(other.surface.flattening, ell.surface.flattening, rtol=2.0e-15)
    assert_allclose(other.zonal(np.int64(2)), ell.j2, rtol=2.0e-15)


def test_spherical_limit_and_weak_oblateness():
    for f in [0.0, 1e-14]:
        ell = LevelEllipsoid(
            Ellipsoid("test", "body", 2 * u.km, f),
            8e6 * u.m**3 / u.s**2,
            0 * u.rad / u.s,
        )
        assert_allclose(ell.surface_potential.m_as(u.m**2 / u.s**2), 4000, rtol=5e-15)
        assert_allclose(ell.j2, (2 - f) * f / 3, rtol=2e-15)
        assert ell.m == 0


@pytest.mark.parametrize("degree", [True, -2, 2.0, 3])
def test_degree_validation(degree):
    with pytest.raises(ValueError, match="even"):
        GRS80.zonal(degree)


def test_reject_invalid_field():
    with pytest.raises(ValueError, match="equatorial"):
        LevelEllipsoid(GRS80.surface, GRS80.gm, 1 * u.rad / u.s)
    with pytest.raises(ValueError, match="angular"):
        LevelEllipsoid(GRS80.surface, GRS80.gm, 0.001 * u.Hz)
    with pytest.raises(ValueError, match="spherical"):
        LevelEllipsoid(Ellipsoid("unit", "test", 1 * u.m, 0), GRS80.gm, GRS80.omega)
    with pytest.raises(ValueError, match="J2"):
        LevelEllipsoid.from_j2("test", "Earth", GRS80.a, GRS80.gm, GRS80.omega, np.nan)
    with pytest.raises(ValueError, match="scalar"):
        LevelEllipsoid(GRS80.surface, [1] * u.m**3 / u.s**2, GRS80.omega)
    with pytest.raises(ValueError, match="convert"):
        LevelEllipsoid(GRS80.surface, GRS80.a, GRS80.omega)


@pytest.mark.parametrize(
    ("f", "rotation", "expected"),
    [
        (1e-14, 1e-14, 3.3333333333333427e-15),
        (0.1, 1e-3, 0.06304117399217762),
        (0.5, 1e-3, 0.24984066251975362),
    ],
)
def test_rotating_surfaces(f, rotation, expected):
    # Direct arctangent expression at 80 decimal digits. Set a and GM
    # to unity so the rotation parameter at the equator is omega squared.
    surface = Ellipsoid("unit", "test", u.Quantity(1, u.m), f)
    field = LevelEllipsoid(
        surface, 1 * u.m**3 / u.s**2, np.sqrt(rotation) * u.rad / u.s
    )

    assert_allclose(field.j2, expected, rtol=3e-15, atol=0)


def test_retain_defining_quadrupole():
    assert GRS80.j2 == GRS80.zonal(2) == 0.00108263
    zero = LevelEllipsoid.from_j2("test", "Earth", GRS80.a, GRS80.gm, GRS80.omega, 0)
    assert zero.surface.flattening > 0
    assert zero.j2 == zero.zonal(2) == 0
