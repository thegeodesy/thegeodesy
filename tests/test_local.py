"""Resolve prescribed axes, free vectors and displaced points separately."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, TensorSamples, VectorSamples, local_components
from thegeodesy.geometry import Ellipsoid, LocalFrame, Position, Site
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


def test_earth_fixed_translation_cancels_but_axes_turn():
    a = 6378137
    xyz = Quantity([a, 0, 0] * u.m, uncertainty=[0, 1, 0])
    origin = replace(ORIGIN, xyz=xyz)
    target = replace(origin, xyz=xyz + Quantity.exact([1000, 0, 0] * u.m))
    local = LocalFrame(origin)
    offset = local.offset(target)
    assert_allclose(
        offset.covariance(xyz[1]).m_as(u.m**2).ravel(), [-1000 / a, 0, 0], rtol=2e-15
    )
    point = local.position([0, 0, 1000] * u.m)
    assert_allclose(
        point.xyz[1].covariance(xyz[1]).m_as(u.m**2), 1 + 1000 / a, rtol=2e-15
    )
    pole = replace(origin, xyz=Quantity([0, 0, a] * u.m, uncertainty=[0, 1, 0]))
    with pytest.raises(ValueError, match="singular"):
        LocalFrame(pole, pole_longitude=0 * u.deg)


@pytest.mark.parametrize("kind", [VectorSamples, TensorSamples])
@pytest.mark.parametrize("axes", ["ENU", "NED"])
def test_angular_responses_against_displaced_site(kind, axes):
    p = Position.from_geodetic(
        32 * u.deg, -67 * u.deg, 42 * u.m, ellipsoid=ELL, frame="F", epoch=T
    )
    xyz = Quantity(p.xyz.nominal, uncertainty=[1, 1, 1])
    sites = FieldSites({"b": Site("B", replace(p, xyz=xyz)), "a": Site("A", ORIGIN)})
    data = np.array(
        [2.0, -7, 3] if kind is VectorSamples else [2.0, -7, 3, 4, 8, 2, -4, 0, 5]
    )
    samples = kind(
        sites,
        tuple(
            ObservationVector(
                sites.ids, Quantity.exact([x, x] * u.m), mask=(False, True)
            )
            for x in data
        ),
        "F",
    )
    rows = local_components(samples, axes=axes)
    assert all(r.ids == sites.ids and r.mask == (False, True) for r in rows)

    def projected(dx):
        matrix = LocalFrame(replace(p, xyz=p.xyz.nominal + dx * u.m), axes).matrix
        if kind is VectorSamples:
            return matrix @ data
        return (matrix @ data.reshape(3, 3) @ matrix.T).ravel()

    # A 10 m step makes central truncation O(3e-12) relative. Allow
    # a few ulps on the components before differencing and division.
    for i, shift in enumerate(10 * np.eye(3)):
        expected = (projected(shift) - projected(-shift)) / 20
        actual = [
            float(r.values[0].covariance(xyz[i]).m_as(u.m**2).item()) for r in rows
        ]
        assert_allclose(actual, expected, atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="body-fixed"):
        local_components(replace(samples, frame="other"))


def test_shared_orientation_path_and_isotropic_invariance():
    a = 6378137
    y = Quantity(0 * u.m, uncertainty=1)
    xyz = Quantity.stack([Quantity.exact(a * u.m), y, Quantity.exact(0 * u.m)])
    sites = FieldSites({"a": Site("A", replace(ORIGIN, xyz=xyz))})
    rows = tuple(ObservationVector(sites.ids, xyz[j : j + 1]) for j in range(3))
    east = local_components(VectorSamples(sites, rows, "F"))[0].values
    assert_allclose(east.uncertainty.std.magnitude, 0, atol=2e-16)

    p = replace(ORIGIN, xyz=Quantity([a, 2000, 3000] * u.m))
    sites = FieldSites({"a": Site("A", p)})
    tensor = TensorSamples(
        sites,
        tuple(
            ObservationVector(sites.ids, Quantity.exact([x] * u.m))
            for x in np.eye(3).ravel()
        ),
        "F",
    )
    assert all(not r.values.uncertainty.missing for r in local_components(tensor))
    with pytest.raises(ValueError, match="meridian"):
        local_components(tensor, pole_longitudes={"wrong": 3 * u.rad})


def test_radial_uncertainty_at_quarter_turn_does_not_rotate_axes():
    zero = Quantity.exact(0 * u.m)
    xyz = Quantity.stack([zero, Quantity(6378137 * u.m), zero])
    local = LocalFrame(replace(ORIGIN, xyz=xyz))
    assert not local.rotate([0, 1, 2] * u.m).uncertainty.missing


def test_small_tensor_anisotropy_survives_large_transverse_component():
    sphere = Ellipsoid("unit", "test", 1 * u.m, 0)
    xyz = Quantity([0, 1, 0] * u.m, uncertainty=[0, 0, 1])
    p = replace(ORIGIN, xyz=xyz, ellipsoid=sphere)
    sites = FieldSites({"s": Site("S", p)})
    data = np.diag([1e17, 1, 2]).ravel()
    tensor = TensorSamples(
        sites,
        tuple(ObservationVector(sites.ids, Quantity.exact([x] * u.m)) for x in data),
        "F",
    )
    # At the equator dT_nu/dz = (T_zz - T_yy)/radius.
    nu = local_components(tensor)[5].values[0]
    assert_allclose(nu.covariance(xyz[2]).m_as(u.m**2), 1, atol=0, rtol=0)
