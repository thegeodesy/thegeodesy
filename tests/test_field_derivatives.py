"""A quadratic scalar surface and a shearing velocity field."""

from dataclasses import replace

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import (
    FieldSites,
    ScalarDerivatives,
    ScalarSamples,
    TensorSamples,
    VectorDerivatives,
    VectorSamples,
)
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch


@pytest.fixture
def points():
    e = Ellipsoid("sphere", "test", 6 * u.km, 0)
    p = Position([2, 3, 0] * u.m, e, "F", Epoch(2451545, scale="tt"))
    return FieldSites({"a": Site("mark", p)})


def rows(values, unit):
    return tuple(ObservationVector(("a",), Quantity.exact([x] * unit)) for x in values)


R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def test_quadratic(points):
    # f = x² + 3xy, at (2, 3, 0) m.
    f = ScalarSamples(points, rows([22], u.m**2)[0])
    g = VectorSamples(points, rows([13, 6, 0], u.m), "F")
    h = TensorSamples(points, rows([2, 3, 0, 3, 0, 0, 0, 0, 0], u.dimensionless), "F")
    assert ScalarDerivatives(f).gradient is None
    assert ScalarDerivatives(f, g).hessian is None

    transformed = ScalarDerivatives(f, g, h).in_frame(R, frame="local")
    assert transformed.samples is f
    assert [v.values.nominal.magnitude[0] for v in transformed.gradient.components] == [
        6,
        -13,
        0,
    ]
    assert [v.values.nominal.magnitude[0] for v in transformed.hessian.components] == [
        0,
        -3,
        0,
        -3,
        2,
        0,
        0,
        0,
        0,
    ]

    for bad in (
        replace(g, sites=FieldSites(points.points)),
        replace(g, frame="other"),
        replace(g, components=rows([1, 2, 3], u.s)),
        replace(g, components=tuple(replace(v, mask=[True]) for v in g.components)),
    ):
        with pytest.raises((TypeError, ValueError)):
            ScalarDerivatives(f, bad, h)
    for value in (
        Quantity.exact([2] * u.dimensionless),
        Quantity([3] * u.dimensionless),
        Quantity([3] * u.dimensionless, uncertainty=1e-200),
    ):
        mixed = list(h.components)
        mixed[1] = replace(mixed[1], values=value)
        with pytest.raises(ValueError, match="symmetric"):
            ScalarDerivatives(f, g, replace(h, components=mixed))


def test_velocity_shear(points):
    v = VectorSamples(points, rows([3, 0, 0], u.mm / u.s), "F")
    j = TensorSamples(points, rows([0, 1, 0, 0, 0, 0, 0, 0, 0], u.mm / u.s / u.m), "F")
    assert VectorDerivatives(v).jacobian is None
    result = VectorDerivatives(v, j).in_frame(R, frame="local")

    assert result.samples.frame == result.jacobian.frame == "local"
    assert [v.values.nominal.magnitude[0] for v in result.jacobian.components] == [
        0,
        0,
        0,
        -1,
        0,
        0,
        0,
        0,
        0,
    ]
    with pytest.raises(ValueError, match="frame"):
        VectorDerivatives(v, replace(j, frame="local"))


def test_angular_gradient(points):
    f = ScalarSamples(points, rows([12], u.deg)[0])
    ratio = VectorSamples(points, rows([1, 2, 3], u.m**-1), "F")
    with pytest.raises(ValueError, match="angle"):
        ScalarDerivatives(f, ratio)
    g = VectorSamples(points, rows([1, 2, 3], u.rad / u.km), "F")
    assert ScalarDerivatives(f, g).gradient is g


def test_unknown_isotropic_term(points):
    f = ScalarSamples(points, rows([1], u.m**2)[0])
    a = ObservationVector(points.ids, Quantity([2] * u.dimensionless))
    z = rows([0], u.dimensionless)[0]
    h = TensorSamples(points, (a, z, z, z, a, z, z, z, a), "F")
    r = np.linalg.qr(np.array([[2, 3, 5], [7, 11, 13], [17, 19, 23]]))[0]
    result = ScalarDerivatives(f, hessian=h).in_frame(r, frame="local")
    for i, row in enumerate(result.hessian.components):
        expected = a if i in (0, 4, 8) else z
        delta = row.values - expected.values
        assert delta.nominal.magnitude[0] == 0
        assert delta.uncertainty.std.magnitude[0] == 0
