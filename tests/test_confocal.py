"""Confocal coordinates checked by Cartesian tangents and normal gravity."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, Position
from thegeodesy.gravity import GRS80, normal_field
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

REF = dict(frame="F", epoch=Epoch(2451545, scale="tt"))


@pytest.mark.parametrize("lat", [-30, 0, 30])
@pytest.mark.parametrize(
    "ell", [GRS80.surface, Ellipsoid("globe", "Earth", 6371 * u.km, 0)]
)
def test_tangents_and_inverse(lat, ell):
    def position(q):
        return Position.from_confocal(
            q[0] * u.rad, q[1] * u.rad, q[2] * u.m, ellipsoid=ell, **REF
        )

    q = np.array([np.deg2rad(lat), np.deg2rad(40), 1e7])
    point = position(q)
    metric = point.confocal_metric
    basis = metric.directions
    assert_allclose(basis @ basis.T, np.eye(3), atol=2e-15, rtol=0)
    assert_allclose([c.nominal.magnitude for c in point.confocal], q, rtol=5e-16)
    # Central differences over 1e-5 radians or 100 m balance
    # truncation and cancellation at the scale of 10,000 km.
    scales = (
        metric.latitude_scale.m_as(u.m / u.rad),
        metric.longitude_scale.m_as(u.m / u.rad),
        metric.axis_scale,
    )
    for step, direction, scale in zip(
        np.diag([1e-5, 1e-5, 100]), basis, scales, strict=True
    ):
        change = position(q + step).xyz - position(q - step).xyz
        assert_allclose(
            change.nominal.magnitude / (2 * step.sum() * scale),
            direction,
            atol=2e-10,
            rtol=0,
        )


def test_surface_and_signed_responses():
    e = Ellipsoid("test", "Earth", 5 * u.km, 0.2)
    shared = Quantity(0.0, uncertainty=1)
    beta = shared * 2e-6 * u.rad
    axis = shared * 3 * u.mm + 4 * u.km
    p = Position.from_confocal(beta, 0 * u.deg, axis, ellipsoid=e, **REF)
    # At the equator, dx/dv=b/a and dz/dβ=b.
    assert_allclose(p.xyz.covariance(shared).m_as(u.mm), [2.4, 0, 8], rtol=2e-15)
    recovered = p.confocal
    assert_allclose(recovered.axis.covariance(shared).m_as(u.mm), 3, rtol=2e-15)
    assert_allclose(recovered.latitude.covariance(shared).m_as(u.rad), 2e-6, rtol=2e-15)

    # GRS80, independent degree-40 normal zonal series in test_height_gravity.
    p = Position.from_geodetic(
        -57 * u.deg, 17 * u.deg, 2 * u.km, ellipsoid=GRS80.surface, **REF
    )
    beta, _, axis = p.confocal
    result = normal_field(beta.nominal, axis.nominal)
    assert_allclose(
        result.gravity.m_as(u.m / u.s**2), 9.810588737080696, atol=2e-14, rtol=0
    )


def test_poles_and_focal_disc():
    e = Ellipsoid("test", "Earth", 5 * u.m, 0.2)
    for z in (-4, 4):
        p = Position([0, 0, z] * u.m, e, **REF)
        assert_allclose(p.confocal.latitude.nominal.m_as(u.deg), np.sign(z) * 90)
        assert p.confocal_metric.longitude_scale.magnitude == 0
        pole = Position.from_confocal(
            np.sign(z) * 5400 * u.arcmin, 25 * u.deg, 4 * u.m, ellipsoid=e, **REF
        )
        assert_allclose(pole.xyz.nominal.magnitude, [0, 0, z], rtol=0, atol=0)
    with pytest.raises(ValueError, match="pole"):
        _ = Position(Quantity([0, 0, 4] * u.m, uncertainty=1), e, **REF).confocal
    with pytest.raises(ValueError, match="disc"):
        _ = Position([1, 0, 0] * u.m, e, **REF).confocal
    with pytest.raises(ValueError, match="positive"):
        Position.from_confocal(0 * u.rad, 0 * u.rad, 0 * u.m, ellipsoid=e, **REF)
    p = Position([1, 0, 1e-9] * u.m, e, **REF)
    assert_allclose(p.confocal.axis.nominal.m_as(u.m), 3e-9 / np.sqrt(8), rtol=2e-15)


def test_nearest_representable_point_outside_focal_rim():
    surface = GRS80.surface
    focal = float(surface.linear_eccentricity.m_as(u.m))
    r = np.nextafter(focal, np.inf)
    point = Position([r, 0, 0] * u.m, surface, **REF)
    # One spacing times the sum of radii gives the squared axis.
    expected = np.sqrt(np.spacing(focal) * (r + focal))
    assert_allclose(point.confocal.axis.nominal.m_as(u.m), expected, rtol=1e-15)
    with pytest.raises(ValueError, match="rounds"):
        Position.from_confocal(
            0 * u.deg, 0 * u.deg, 0.1 * u.mm, ellipsoid=surface, **REF
        )
