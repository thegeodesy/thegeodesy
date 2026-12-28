"""Resolve prescribed axes, free vectors and displaced points separately."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, LocalFrame, Position
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval

ELL = Ellipsoid("test", "Earth", 6378137 * u.m, 1 / 298.257223563)
T = Epoch(2451545, scale="tt")
ORIGIN = Position([6378137, 0, 0] * u.m, ELL, "F", T)


@pytest.mark.parametrize(
    "axes, expected", [("ENU", [3, -7, 0.25]), ("NED", [-7, 3, -0.25])]
)
def test_inclined_station(axes, expected):
    # Solve the ellipsoid equation with a prescribed normal, avoiding
    # both the forward geodetic conversion and the local frame code.
    up = np.array([12, -16, 15]) / 25
    east = np.array([4, 3, 0]) / 5
    north = np.array([-9, 12, 20]) / 25
    normal = up * np.square([6378137.0, 6378137.0, 6356752.314245179])
    origin = replace(ORIGIN, xyz=(normal / np.sqrt(normal @ up) + 120 * up) * u.m)
    frame = LocalFrame(origin, axes)
    delta = 3 * east - 7 * north + 0.25 * up
    target = replace(origin, xyz=origin.xyz + delta * u.m)
    # Nanometre subtraction error on an Earth-size baseline.
    assert_allclose(frame.offset(target).nominal.m_as(u.m), expected, atol=2e-9, rtol=0)
    assert_allclose(
        frame.position(expected * u.m).xyz.nominal.m_as(u.m),
        target.xyz.nominal.magnitude,
        atol=2e-9,
        rtol=0,
    )
    assert_allclose(
        frame.rotate(delta * u.uGal).nominal.m_as(u.uGal), expected, atol=4e-15, rtol=0
    )
    assert_allclose(np.linalg.det(frame.matrix), 1, rtol=8e-16)
    assert_allclose(frame.matrix @ frame.matrix.T, np.eye(3), rtol=0, atol=1e-15)


def test_axis_order_and_shared_vector_responses():
    q = Quantity([1, 2, 3] * u.mm, uncertainty=[0.1, 0.2, 0.3])
    frame = LocalFrame(ORIGIN)
    xyz = frame.rotate(q, inverse=True)
    assert_allclose(xyz.nominal.magnitude, [3, 1, 2])
    assert_allclose(
        xyz.covariance(q).m_as(u.mm**2),
        [[0, 0, 0.09], [0.01, 0, 0], [0, 0.04, 0]],
        rtol=1e-15,
    )
    unknown = Quantity(0 * u.mm)
    vector = Quantity.stack([unknown, q[0], q[1]])
    rotated = frame.rotate(vector)
    assert not rotated[:2].uncertainty.missing
    assert rotated[2].uncertainty.missing


def test_polar_meridian_and_reference_checks():
    for sign in (-1, 1):
        pole = replace(ORIGIN, xyz=[0, 0, sign * 6371] * u.km)
        with pytest.raises(ValueError, match="meridian"):
            LocalFrame(pole)
        frame = LocalFrame(pole, pole_longitude=90 * u.deg)
        assert_allclose(
            frame.matrix, [[-1, 0, 0], [0, -sign, 0], [0, 0, sign]], atol=0, rtol=0
        )
    frame = LocalFrame(ORIGIN)
    for other in (
        replace(ORIGIN, frame="G"),
        replace(ORIGIN, epoch=T + Interval(1)),
        replace(ORIGIN, ellipsoid=Ellipsoid("other", "body", 6371 * u.km, 0)),
    ):
        with pytest.raises(ValueError, match="Match"):
            frame.offset(other)
    with pytest.raises(ValueError, match="meridian"):
        LocalFrame(ORIGIN, pole_longitude=0 * u.rad)
    with pytest.raises(ValueError, match="axes"):
        LocalFrame(ORIGIN, "NEU")
    with pytest.raises(ValueError):
        frame.position([1, 2, 3] * u.s)
    with pytest.raises(ValueError, match="linear"):
        frame.rotate(u.Quantity([1, 2, 3], u.degC))


@pytest.mark.parametrize("meridian", [90 * u.deg, 5400 * u.arcmin, 100 * u.grad])
def test_cardinal_polar_azimuth_does_not_spread_unknown_errors(meridian):
    pole = replace(ORIGIN, xyz=[0, 0, 6371] * u.km)
    frame = LocalFrame(pole, pole_longitude=meridian)
    q = Quantity.stack(
        [Quantity(1 * u.m), Quantity.exact(0 * u.m), Quantity.exact(0 * u.m)]
    )
    local = frame.rotate(q)
    assert local[0].uncertainty.missing and not local[1:].uncertainty.missing
    frame.pole_longitude.ito(u.deg)
    assert_allclose(frame.matrix[0], [-1, 0, 0], atol=0, rtol=0)
    half = LocalFrame(pole, pole_longitude=-2 * meridian)
    assert_allclose(half.matrix[0], [0, -1, 0], atol=0, rtol=0)
