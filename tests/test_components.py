"""Velocity and nonsymmetric gradient controls in local frames."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, TensorSamples, VectorSamples, combine, rotate
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch


@pytest.fixture
def sites():
    p = Position(
        [6, 0, 0] * u.km,
        Ellipsoid("sphere", "test", 6 * u.km, 0),
        "F",
        Epoch(2451545, scale="tt"),
    )
    return FieldSites(dict.fromkeys(["b", "a"], Site("mark", p)))


def row(q):
    return ObservationVector(("b", "a"), q, [False, True])


def test_signed_velocity(sites):
    speed = Quantity([10, -20] * u.cm / u.s, uncertainty=[2, 3])
    x = row(speed.to(u.m / u.s))
    y = row(speed * 2)
    z = row(Quantity([1, 1] * u.m / u.s))
    v = VectorSamples(sites, [x, y, z], "XYZ")
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    out = rotate(v, [r, r.T], frame="horizontal")
    a, b, c = out.components

    assert out.sites is sites and out.frame == "horizontal"
    assert a.mask == x.mask
    np.testing.assert_allclose(a.values.nominal.magnitude, [-0.2, -0.4])
    np.testing.assert_allclose(
        a.values.covariance(b.values).m_as((u.cm / u.s) ** 2), np.diag([-8, -18])
    )
    assert c.values[0].uncertainty.missing
    assert not a.values[0].uncertainty.missing
    assert (
        rotate(out, [r.T, r], frame="XYZ").components[2].values[0] - z.values[0]
    ).uncertainty.std.magnitude == 0


def test_nonsymmetric_tensor(sites):
    shear = Quantity([2, 3] / u.s, uncertainty=0.1)
    t = np.arange(1, 10).reshape(3, 3)
    field = TensorSamples(sites, tuple(row(shear * int(i)) for i in t.flat), "XYZ")
    r = np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]])
    result = rotate(field, r, frame="rotated")
    expected = r @ t @ r.T

    np.testing.assert_allclose(
        [v.values.nominal.magnitude[0] for v in result.components],
        2 * expected.ravel(),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        [v.values.covariance(shear).m_as(1 / u.s**2)[1, 1] for v in result.components],
        0.01 * expected.ravel(),
        atol=1e-16,
    )


def test_reject_incompatible_axes(sites):
    x = row(Quantity.exact([1, 2] * u.m))
    v = VectorSamples(sites, (x, x, x), "F")
    for r in (
        -np.eye(3),
        2 * np.eye(3),
        np.eye(3) * u.m,
        np.ones((1, 3, 3)),
        np.eye(3, dtype=complex),
        np.ma.array(np.eye(3)),
        [np.ma.array(np.eye(3), mask=True), np.eye(3)],
        [np.eye(3) * u.m, np.eye(3) * u.s],
    ):
        with pytest.raises((TypeError, ValueError)):
            rotate(v, r, frame="G")
    for bad in (
        ObservationVector(x.ids, x.values),
        row(Quantity.exact([1, 2] * u.s)),
        x.take(["a", "b"]),
    ):
        with pytest.raises((TypeError, ValueError)):
            VectorSamples(sites, (x, bad, x), "F")


def test_affine_temperature_component(sites):
    temperature = row(Quantity.exact(u.Quantity([12, 14], u.degC)))
    with pytest.raises(ValueError, match="linear"):
        VectorSamples(sites, (temperature,) * 3, "F")


@pytest.mark.parametrize(("kind", "size"), [(VectorSamples, 3), (TensorSamples, 9)])
def test_unchanged_frame_requires_identity(sites, kind, size):
    zero = row(Quantity.exact([0, 0] * u.m))
    samples = kind(sites, (zero,) * size, "local")

    assert rotate(samples, np.eye(3), frame="local").frame == "local"
    with pytest.raises(ValueError, match="frame"):
        rotate(samples, np.diag([-1, -1, 1]), frame="local")


def test_frame_comparison_is_independent_of_summation_order(sites):
    row_x = row(Quantity.exact([1, 2] * u.m))
    v = VectorSamples(sites, (row_x,) * 3, sites.frame)

    def local(angle):
        c, s = np.cos(angle), np.sin(angle)
        return rotate(v, [[c, -s, 0], [s, c, 0], [0, 0, 1]], frame="local")

    # Adjacent changes lie within the 1e-13 allowance, the full span does not.
    a, b, c = map(local, [0, 8e-14, 1.6e-13])
    for args in ((a, b, c), (a, c, b), (b, a, c)):
        with pytest.raises(ValueError, match="frame"):
            combine(*args)
