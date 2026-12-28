import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.gravity import GRS80, harmonic_field, radial_factors, zonal_potential
from thegeodesy.numerics import Harmonics

R = 6400 * u.km
MODEL = Harmonics([1], [0])
PARAMETERS = dict(gm=4.096e14 * u.m**3 / u.s**2, reference_radius=R)
ACCEL = u.m / u.s**2


def test_radial_and_centrifugal():
    r = np.array([2.0, 0.99, 1.0, 0.99]) * R
    phi = np.deg2rad([0.0, 30.0, 90.0, 30.0])
    cos = np.where(phi == np.pi / 2, 0.0, np.cos(phi))
    rate = 1.0e-4
    result = harmonic_field(
        MODEL,
        phi * u.rad,
        18 * u.deg,
        r,
        omega=rate * u.rad / u.s,
        block_size=2,
        **PARAMETERS,
    )
    distance = r.m_as(u.m)
    g = rate**2 * distance * cos
    outward = -4.096e14 / distance**2 + g * cos
    np.testing.assert_array_equal(result.east.magnitude, 0)
    np.testing.assert_allclose(result.north.m_as(ACCEL), -g * np.sin(phi), rtol=1e-15)
    np.testing.assert_allclose(result.outward.m_as(ACCEL), outward, rtol=1e-15)
    np.testing.assert_allclose(
        result.magnitude.m_as(ACCEL), np.hypot(outward, g * np.sin(phi)), rtol=1e-15
    )
    np.testing.assert_allclose(
        result.potential.m_as(u.m**2 / u.s**2),
        4.096e14 / distance + 0.5 * g * distance * cos,
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        radial_factors(2, r, reference_radius=R),
        (6400000 / distance[:, None]) ** np.arange(3),
        rtol=1e-15,
    )


def test_degree_one_at_poles():
    r = np.array([1.0, 1.1, 2.0]) * R
    pole = np.array([90, -90, 90])
    lon = np.deg2rad([0, 40, -87])
    # V=GM*a*y/r³. Horizontal acceleration survives even when V=0.
    coeff = Harmonics([0, 0, 0], [0, 0, 1 / np.sqrt(3)])
    actual = harmonic_field(coeff, pole * u.deg, lon * u.rad, r, **PARAMETERS)
    factor = 10 * (R / r).magnitude ** 3
    np.testing.assert_array_equal(actual.potential.magnitude, 0)
    np.testing.assert_array_equal(actual.outward.magnitude, 0)
    np.testing.assert_allclose(
        actual.north.m_as(ACCEL), -np.sign(pole) * factor * np.sin(lon), rtol=2e-15
    )
    np.testing.assert_allclose(
        actual.east.m_as(ACCEL), factor * np.cos(lon), rtol=2e-15
    )


def test_normal_zonals():
    n = 10
    coeff = np.zeros((2, n + 1, n + 1))
    coeff[0, 0, 0] = 1
    for k in range(2, n + 1, 2):
        coeff[0, k, 0] = -GRS80.zonal(k) / np.sqrt(2 * k + 1)
    phi = np.array([-80.0, -20.0, 0.0, 65.0]) * u.deg
    r = np.array([6360, 6378, 6400, 6750]) * u.km
    actual = harmonic_field(
        Harmonics.from_arrays(coeff),
        phi,
        5 * u.deg,
        r,
        gm=GRS80.gm,
        reference_radius=GRS80.a,
        omega=GRS80.omega,
    )
    expected = zonal_potential(phi, r, degree=n, centrifugal=True)
    np.testing.assert_allclose(
        actual.potential.magnitude, expected.magnitude, rtol=1e-15
    )


def test_require_physical_site_and_constants():
    for phi, lon, r in [
        (91 * u.deg, 0 * u.deg, R),
        (0 * u.deg, 1 * u.dimensionless, R),
        (0 * u.rad, 0 * u.deg, 0 * u.m),
        (np.zeros((1, 2)) * u.rad, np.ones(2) * u.rad, R),
    ]:
        with pytest.raises(ValueError):
            harmonic_field(MODEL, phi, lon, r, **PARAMETERS)
    for kw in [
        dict(gm=-PARAMETERS["gm"]),
        dict(omega=1 / u.s),
        dict(reference_radius=0 * u.m),
    ]:
        with pytest.raises(ValueError):
            harmonic_field(MODEL, 0 * u.rad, 0 * u.rad, R, **(PARAMETERS | kw))
    with pytest.raises(FloatingPointError):
        radial_factors(2190, 1 * u.m, reference_radius=R)


def test_cartesian_gradient_of_sectoral_potential():
    # V = GM a² (x² - y² + 4xy) / r^5, independent of rotation.
    c, s = np.zeros((2, 6))
    c[-1], s[-1] = np.array([2, 4]) / np.sqrt(15)
    phi, lam = np.deg2rad([[-30, 8, 55, 8], [-158, 17, 90, 17]])
    r = R * np.array([0.999, 1.0, 1.03, 1.2])
    a, b = np.sin(phi), np.cos(phi)
    x, y = b * np.cos(lam), b * np.sin(lam)
    radial = np.array([x, y, a])
    north = np.array([-a * np.cos(lam), -a * np.sin(lam), b])
    east = np.array([-np.sin(lam), np.cos(lam), np.zeros_like(lam)])
    f = x * x - y * y + 4 * x * y
    derivative = np.array([2 * x + 4 * y, -2 * y + 4 * x, np.zeros_like(x)])
    gradient = 10 * (R / r).magnitude ** 4 * (derivative - 5 * radial * f)

    field = harmonic_field(Harmonics(c, s), phi * u.rad, lam * u.rad, r, **PARAMETERS)

    for component, axis in zip(field[1:], (radial, north, east), strict=True):
        np.testing.assert_allclose(
            component.m_as(ACCEL), np.sum(gradient * axis, axis=0), atol=4e-14, rtol=0
        )
