"""Independent quadrature and short arcs on known surfaces."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from thegeodesy import u
from thegeodesy.geometry import (
    Ellipsoid,
    auxiliary_latitudes,
    meridian_arc,
    parallel_arc,
)

EARTH = Ellipsoid("WGS84", "Earth", 6378137 * u.m, 1 / 298.257223563)


@pytest.mark.parametrize("f", [0.0, 1e-12, 1 / 298.257223563, 0.55])
def test_meridian_and_authalic_integrals(f):
    ell = Ellipsoid("test", "body", 1 * u.m, f)
    r = 1 - f

    # Parametrise the meridian ellipse, then integrate revolved strips.
    def speed(t):
        return np.hypot(np.sin(t), r * np.cos(t))

    def area(t):
        return np.cos(t) * speed(t)

    beta = np.array([-1.4, -0.72, 0.0, 0.05, 1.3])
    phi = np.arctan2(np.sin(beta), r * np.cos(beta)) * u.rad
    angles = auxiliary_latitudes(phi, ellipsoid=ell)
    assert_allclose(angles.reduced.magnitude, beta, atol=5e-16, rtol=0)
    assert_allclose(
        angles.geocentric.magnitude,
        np.arctan2(r * np.sin(beta), np.cos(beta)),
        rtol=1e-15,
    )
    strip = [quad(area, 0, t, epsabs=1e-14, epsrel=1e-13)[0] for t in beta]
    half = quad(area, 0, np.pi / 2, epsabs=1e-14, epsrel=1e-13)[0]
    assert_allclose(
        np.sin(angles.authalic.magnitude), strip / np.float64(half), rtol=2e-13
    )
    arcs = meridian_arc(phi[0], phi, ellipsoid=ell)
    assert_allclose(
        arcs.magnitude,
        [quad(speed, beta[0], t, epsabs=1e-14, epsrel=1e-13)[0] for t in beta],
        atol=3e-13,
        rtol=0,
    )
    assert_allclose(
        meridian_arc(phi, phi[0], ellipsoid=ell).magnitude,
        -arcs.magnitude,
        atol=1e-15,
        rtol=0,
    )


def test_polar_caps_and_unwrapped_parallel():
    phi = [-90, -89.99999999, 89.99999999, 90] * u.deg
    for angle in auxiliary_latitudes(phi, ellipsoid=EARTH):
        a = angle.magnitude
        assert a[-1] == np.pi / 2 and a[-2] < a[-1]
        assert_allclose(a, -a[::-1], rtol=0, atol=0)
    assert_allclose(
        parallel_arc([90, 0, -90] * u.deg, -2 * u.rev, ellipsoid=EARTH).magnitude,
        [0, -4 * np.pi * 6378137, 0],
        rtol=2e-15,
    )


def test_submillimetre_arc_and_sphere():
    lat = 0.75
    finish = lat + 2**-36
    arc = meridian_arc(lat * u.rad, finish * u.rad, ellipsoid=EARTH)
    midpoint = EARTH.curvature_radii((finish + lat) / 2 * u.rad).meridian
    assert_allclose(arc.magnitude, midpoint.magnitude * (finish - lat), rtol=2e-15)
    sphere = Ellipsoid("globe", "body", 6000 * u.km, 0.0)
    assert_allclose(
        meridian_arc(-90 * u.deg, 100 * u.grad, ellipsoid=sphere).m_as(u.km),
        6000 * np.pi,
    )
    with pytest.raises(ValueError, match="matching"):
        meridian_arc(np.zeros((2, 1)) * u.deg, np.zeros(2) * u.rad, ellipsoid=EARTH)
    with pytest.raises(ValueError, match="angle"):
        parallel_arc(1 * u.deg, 1 * u.dimensionless, ellipsoid=EARTH)
