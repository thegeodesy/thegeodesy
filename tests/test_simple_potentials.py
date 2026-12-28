"""Independent analytic controls for static gravitation and rotation."""

from dataclasses import replace

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.fields import FieldSites, combine
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import centrifugal, monopole, radial_gravity
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch


def points(*coords):
    e = Ellipsoid("sphere", "test", 5 * u.km, 0)
    t = Epoch(2451545, scale="tt")
    return FieldSites(
        {str(i): Site("A", Position(x, e, "F", t)) for i, x in enumerate(coords)}
    )


def array(field, unit):
    return np.stack([c.values.nominal.m_as(unit) for c in field.components], axis=1)


def test_rotation_and_linear_superposition():
    s = points([-3, 4, 0] * u.km, [0, 0, -5] * u.km)
    omega = Quantity(1e-4 * u.rad / u.s, uncertainty=1e-6)
    rotation = centrifugal(s, omega, body="test")
    gravity = monopole(s, 0.25 * u.km**3 / u.s**2, body="test")

    np.testing.assert_allclose(
        array(gravity.gradient, u.m / u.s**2), [[6, -8, 0], [0, 0, 10]], rtol=2e-15
    )
    h = array(gravity.hessian, u.s**-2).reshape(-1, 3, 3)
    np.testing.assert_allclose(
        h[0],
        0.002 * np.array([[0.08, -1.44, 0], [-1.44, 0.92, 0], [0, 0, -1]]),
        atol=1e-18,
        rtol=3e-15,
    )
    np.testing.assert_allclose(h[1], 0.002 * np.diag([-1, -1, 2]), rtol=2e-15)
    np.testing.assert_allclose(
        rotation.samples.rows.values.nominal.magnitude, [0.125, 0], rtol=2e-15
    )
    np.testing.assert_allclose(
        array(rotation.gradient, u.m / u.s**2),
        [[-3e-5, 4e-5, 0], [0, 0, 0]],
        rtol=2e-15,
    )
    np.testing.assert_allclose(
        array(rotation.hessian, u.s**-2),
        [np.diag([1e-8, 1e-8, 0]).ravel()] * 2,
        rtol=2e-15,
    )
    total = radial_gravity(combine(gravity, rotation))
    np.testing.assert_allclose(
        total.inward.values.nominal.magnitude, [10 - 5e-5, 10], rtol=2e-15
    )
    np.testing.assert_allclose(
        total.inward.values.covariance(omega).m_as(u.rad * u.m / u.s**3),
        [-1e-12, 0],
        rtol=3e-15,
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_position_and_mass_response(sign):
    r = Quantity([0, 0, sign * 5000] * u.m, uncertainty=[2, 3, 1])
    gm = Quantity(2.5e8 * u.m**3 / u.s**2, uncertainty=50)
    field = monopole(points(r), gm, body="test")
    y = radial_gravity(field)
    np.testing.assert_allclose(
        y.potential.values.covariance(r).m_as(u.m**3 / u.s**2),
        [[0, 0, -10 * sign]],
        rtol=2e-15,
    )
    np.testing.assert_allclose(
        y.inward.values.covariance(r).m_as(u.m**2 / u.s**2),
        [[0, 0, -0.004 * sign]],
        rtol=3e-15,
    )
    np.testing.assert_allclose(
        y.inward.values.covariance(gm).m_as(u.m**4 / u.s**4), [1e-4], rtol=2e-15
    )
    np.testing.assert_allclose(
        field.hessian.components[8].values.covariance(r).m_as(u.m / u.s**2),
        [[0, 0, -2.4e-6 * sign]],
        rtol=3e-15,
    )


def test_parameter_and_axis_checks():
    s = points([1, 2, 3] * u.km)
    for rate in (-1 * u.rad / u.s, 1 / u.s, [1] * u.rad / u.s):
        with pytest.raises(ValueError):
            centrifugal(s, rate, body="test")
    for mass in (0 * u.m**3 / u.s**2, [1] * u.m**3 / u.s**2):
        with pytest.raises(ValueError):
            monopole(s, mass, body="test")
    with pytest.raises(ValueError, match="body"):
        monopole(s, 1 * u.m**3 / u.s**2, body="other")
    f = centrifugal(s, 0 * u.deg / u.s, body="test")
    for bad in (None, replace(f.gradient, frame="other")):
        with pytest.raises(ValueError):
            radial_gravity(replace(f, gradient=bad))


def test_shared_fractional_scale_cancels_in_gravity():
    scale = Quantity(0.0)
    xyz = (1 + scale) * ([6371000, 0, 0] * u.m)
    gm = (1 + 2 * scale) * (3.6e14 * u.m**3 / u.s**2)
    y = radial_gravity(monopole(points(xyz), gm, body="test"))
    assert y.potential.values.uncertainty.missing
    assert y.inward.values.uncertainty.std.magnitude[0] == 0


def test_rotate_back_to_body_axes_before_projection():
    sites = points([5, 0, 0] * u.km, [0, 5, 0] * u.km)
    gravity = monopole(sites, 0.25 * u.km**3 / u.s**2, body="test")
    half_turn = np.diag([-1, -1, 1])
    rotations = [np.eye(3), half_turn]

    with pytest.raises(ValueError, match="frame"):
        gravity.in_frame(rotations, frame=sites.frame)

    local = gravity.in_frame(rotations, frame="local")
    with pytest.raises(ValueError, match="body-fixed"):
        radial_gravity(local)
    with pytest.raises(ValueError, match="frame"):
        local.in_frame(np.eye(3), frame=sites.frame)

    # The permutation and half-turn do not commute. Undo them together.
    # GM/r² is 10 m/s² at both sites.
    cycle = np.eye(3)[[1, 2, 0]]
    tilted = local.in_frame(cycle, frame="tilted")
    restored = tilted.in_frame(rotations @ cycle.T, frame=sites.frame)
    projected = radial_gravity(restored).inward.values
    np.testing.assert_allclose(projected.nominal.m_as(u.m / u.s**2), 10, rtol=2e-15)


def test_incompatible_rotations_with_one_name():
    sites = points([5, 0, 0] * u.km)
    field = monopole(sites, 0.25 * u.km**3 / u.s**2, body="test")
    first = field.in_frame(np.diag([-1, -1, 1]), frame="local")
    second = field.in_frame(np.diag([1, -1, -1]), frame="local")

    with pytest.raises(ValueError, match="frame"):
        combine(first, second)
    with pytest.raises(ValueError, match="frame"):
        replace(first, hessian=second.hessian)
