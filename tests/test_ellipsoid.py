"""Independent integrals and principal sections of a spheroid."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid


@pytest.mark.parametrize("f", [0.0, 1e-12, 1 / 298.257223563, 0.4, 0.95])
def test_surface_and_volume(f):
    a = 6000000.0
    b = a * (1 - f)
    ell = Ellipsoid("test", "body", 6000 * u.km, f)
    assert ell.semi_minor_axis.m_as(u.m) == b
    # Integrate the areas of horizontal disc sections over z/b.
    volume = 2 * np.pi * a**2 * b * quad(lambda t: 1 - t * t, 0, 1)[0]
    # Independent surface quadrature with squared axis weights.
    area = (
        4
        * np.pi
        * a
        * quad(lambda t: np.hypot(b * np.sqrt(1 - t * t), a * t), 0, 1, epsrel=1e-13)[0]
    )
    assert_allclose(ell.volume.m_as(u.m**3), volume, rtol=2e-15)
    assert_allclose(ell.surface_area.m_as(u.m**2), area, rtol=2e-13)
    assert_allclose(ell.mean_radius.m_as(u.m), (2 * a + b) / 3, rtol=1e-15)
    assert_allclose(4 * np.pi * ell.authalic_radius.m_as(u.m) ** 2, area, rtol=2e-13)
    assert_allclose(
        4 * np.pi / 3 * ell.volumetric_radius.m_as(u.m) ** 3, volume, rtol=3e-15
    )
    assert_allclose(
        ell.linear_eccentricity.m_as(u.m) ** 2, a * a - b * b, atol=0.02, rtol=1e-15
    )
    assert_allclose(
        ell.second_eccentricity_squared,
        (ell.linear_eccentricity.m_as(u.m) / b) ** 2,
        rtol=1e-15,
    )


def test_principal_sections_and_spherical_limit():
    # a = 5, b = 4. At a surface normal (3,0,4)/5, the parallel's
    # radius follows from x = a² nx / hypot(a nx, b nz).
    ell = Ellipsoid("oblate", "body", 5 * u.m, 0.2)
    phi = np.arctan2(4, 3)
    m, n = ell.curvature_radii(np.array([[-np.pi / 2, 0], [phi, np.pi / 2]]) * u.rad)
    assert_allclose(
        m.m_as(u.m), [[25 / 4, 16 / 5], [400 / (9 + 3.2**2) ** 1.5, 25 / 4]], rtol=2e-15
    )
    assert_allclose(
        n.m_as(u.m), [[25 / 4, 5], [25 / np.hypot(3, 3.2), 25 / 4]], rtol=2e-15
    )

    ball = Ellipsoid("sphere", "body", 2 * u.km, 0)
    r = ball.curvature_radii([0, 17, 90] * u.deg)
    assert_allclose(r.mean_curvature.m_as(u.km**-1), 0.5, rtol=1e-15)
    assert_allclose(r.gaussian_curvature.m_as(u.km**-2), 0.25, rtol=1e-15)
    flat = Ellipsoid("disc limit", "body", 1 * u.m, np.nextafter(1.0, 0.0))
    assert_allclose(flat.surface_area.m_as(u.m**2), 2 * np.pi, rtol=1e-15)
    assert_allclose(
        flat.curvature_radii(90 * u.deg).meridian.m_as(u.m), 2**53, rtol=1e-15
    )


@pytest.mark.parametrize(
    "bad",
    [
        12,
        0 * u.dimensionless,
        91 * u.deg,
        np.inf * u.rad,
        (2 + 1j) * u.rad,
        u.Quantity(np.ma.array([1, 2], mask=[False, True]), u.deg),
    ],
)
def test_invalid_latitude(bad):
    with pytest.raises((TypeError, ValueError)):
        Ellipsoid("ell", "body", 1 * u.m, 0.1).curvature_radii(bad)


@pytest.mark.parametrize(
    "limit", [90 * u.deg, 5400 * u.arcmin, 100 * u.grad, np.pi / 2 * u.rad]
)
def test_quarter_turn_in_input_unit(limit):
    ell = Ellipsoid("ell", "body", 5 * u.m, 0.2)
    for sign in (-1, 1):
        assert_allclose(
            ell.curvature_radii(sign * limit).meridian.m_as(u.m), 6.25, rtol=1e-15
        )
        with pytest.raises(ValueError, match="Latitude"):
            ell.curvature_radii(
                sign * np.nextafter(float(limit.magnitude), np.inf) * limit.units
            )
