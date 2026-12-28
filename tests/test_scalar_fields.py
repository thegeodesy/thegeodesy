"""Unit conversion, order and missing information for a radial field."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import FieldSites, ScalarField, ScalarSamples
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
    p2 = Position([0, 6, 0] * u.km, p.ellipsoid, p.frame, Epoch(2451546, scale="tt"))
    return FieldSites({"b": Site("first", p), "a": Site("second", p2)})


def test_shared_reference_and_mask(sites):
    zero = Quantity(6 * u.km)
    shift = Quantity(0 * u.m, uncertainty=2)

    def model(points):
        return ObservationVector(
            points.ids, points.radii - zero + shift + [1, 2] * u.m, [True, False]
        )

    samples = ScalarField(u.cm, model, "test").sample(sites)
    subset = samples.take(iter(["a", "b"]))

    assert subset.sites.ids == subset.rows.ids == ("a", "b")
    assert subset.rows.mask == (False, True)
    assert subset.sites.epochs == sites.epochs[::-1]
    assert subset.sites.points["a"] is sites.points["a"]
    q = subset.rows.values
    assert q.nominal.units == u.cm
    np.testing.assert_allclose(q.nominal.magnitude, [200, 100])
    assert q[0].uncertainty.missing
    assert (q[0] - q[1]).uncertainty.std.magnitude == 0
    np.testing.assert_allclose(
        (q + zero).covariance(shift).m_as(u.cm * u.m), [400, 400]
    )


def test_scalar_model_contract(sites):
    def model(points):
        return ObservationVector(points.ids, points.radii)

    for field in (
        ScalarField(u.s, model),
        ScalarField(u.m, model, "other"),
        ScalarField(u.m, lambda p: model(p).take(["a", "b"])),
    ):
        with pytest.raises((ValueError, TypeError)):
            field.sample(sites)
    with pytest.raises(TypeError):
        ScalarField(u.m, lambda p: p.radii).sample(sites)
    with pytest.raises(TypeError):
        ScalarField(1 * u.m, model)
    with pytest.raises(ValueError):
        ScalarSamples(sites, model(sites).take(["a"]))
