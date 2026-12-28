"""Height method controls, signed derivatives and paired propagation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import (
    GRS80,
    LevelEllipsoid,
    normal_gravity,
    surface_gravity,
    vertical_gradient,
)
from thegeodesy.metrology import Quantity

G = u.m / u.s**2
PHI = [38, -57, 45] * u.deg
H = [6, 2, -0.25] * u.km
# Differentiate a 65-digit, degree-40 normal zonal potential in Cartesian
# coordinates, then its gradient norm along the normal and the meridian.
DH = np.array([-3.077438940954759e-6, -3.081802181888535e-6, -3.085960987196215e-6])
DPHI = np.array([0.050290603627906064, -0.047469284120826315, 0.05185818219471751])


@pytest.mark.parametrize(
    ("law", "expected"),
    [
        ("closed", [9.781438915074778, 9.810588737080696, 9.806970647422348]),
        ("latitude", [9.781439211276714, 9.81058878884868, 9.806970635077668]),
        ("equator", [9.781439429554514, 9.810588928518852, 9.806970620656882]),
        ("linear", [9.781413609551679, 9.810583239240025, 9.80697070252277]),
    ],
)
def test_distinct_laws(law, expected):
    value = normal_gravity(PHI, ellipsoidal_height=H, law=law)
    assert_allclose(value.m_as(G), expected, rtol=0, atol=2e-14)
    plus = normal_gravity(PHI, ellipsoidal_height=H + 5 * u.m, law=law)
    minus = normal_gravity(PHI, ellipsoidal_height=H - 5 * u.m, law=law)
    actual = vertical_gradient(PHI, ellipsoidal_height=H, law=law)
    # 10 m difference resolves about 1e-15 s^-2 in binary64.
    assert_allclose(
        actual.m_as(u.s**-2),
        ((plus - minus) / (10 * u.m)).m_as(u.s**-2),
        atol=2e-15,
        rtol=0,
    )


def test_surface_gradient_from_mean_curvature():
    phi = np.linspace(-90, 90, 181) * u.deg
    e2 = GRS80.e2
    d = 1 - e2 * np.sin(phi.m_as(u.rad)) ** 2
    inv_n = np.sqrt(d) / float(GRS80.a.magnitude)
    inv_m = inv_n * d / (1 - e2)
    expected = (
        -surface_gravity(phi).m_as(G) * (inv_n + inv_m)
        - 2 * float(GRS80.omega.magnitude) ** 2
    )

    assert_allclose(vertical_gradient(phi).m_as(u.s**-2), expected, rtol=4e-15)
    assert_allclose(
        vertical_gradient(PHI, ellipsoidal_height=H).m_as(u.s**-2), DH, rtol=4e-15
    )


def test_common_error_cross_covariance_in_mixed_units():
    # One latent tilt changes both latitude and height. Retain its
    # sign at southern latitudes before forming the outer product.
    common = Quantity(0.0, uncertainty=1)
    lat = common * (2e-6 * u.rad) + PHI
    height = common * (3 * u.cm) + H
    g = normal_gravity(lat.to(u.deg), ellipsoidal_height=height.to(u.km))

    column = DPHI * 2e-6 + DH * 0.03
    # Partial cancellation in the first and last rows.
    assert_allclose(
        g.covariance(g).m_as(G**2), np.outer(column, column), rtol=3e-12, atol=0
    )
    assert g.covariance(common).magnitude[1] < 0


def test_unmeasured_scalar_is_common_and_pole_sensitivity_vanishes():
    height = Quantity(1 * u.km, name="altitude")
    result = normal_gravity(PHI, ellipsoidal_height=height)
    assert result.uncertainty.missing == ("altitude",)
    assert next(iter(result.responses.values())).shape == (3, 1)

    pole = normal_gravity(Quantity(90 * u.deg), ellipsoidal_height=0 * u.m)
    assert not pole.uncertainty.missing


def test_require_explicit_law_and_geometric_support():
    for z in [-6370 * u.km, [2, 3] * u.m, 4 * u.s]:
        with pytest.raises(ValueError):
            normal_gravity(PHI, ellipsoidal_height=z)
    with pytest.raises(ValueError, match="law"):
        normal_gravity(PHI, ellipsoidal_height=H, law="automatic")
    with pytest.raises(ValueError, match="disc"):
        normal_gravity(0 * u.deg, ellipsoidal_height=-6000 * u.km)


def test_sphere_has_no_latitude_response():
    sphere = LevelEllipsoid(
        Ellipsoid("sphere", "test", 1 * u.km, 0), 2e6 * u.m**3 / u.s**2, 0 * u.rad / u.s
    )
    lat = Quantity([20, 30, 40, 50, 60] * u.deg, name="latitude")
    height = Quantity(1 * u.km, uncertainty=0.001)
    result = normal_gravity(lat, ellipsoidal_height=height, field=sphere)
    assert not result.uncertainty.missing
    assert_allclose(result.nominal.m_as(G), [0.5] * 5)
    assert_allclose(result.uncertainty.std.m_as(G), 0.0005, rtol=1e-15)
