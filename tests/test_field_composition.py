"""Signed, unit-aware superposition with common source effects."""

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
    combine,
)
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch


@pytest.fixture
def sample():
    p = Position(
        [1, 2, 3] * u.m,
        Ellipsoid("e", "test", 6 * u.km, 0),
        "F",
        Epoch(2451545, scale="tt"),
    )
    s = FieldSites({"b": Site("mark", p)})
    return ScalarSamples(s, ObservationVector(s.ids, Quantity([2] * u.m)))


def test_residual(sample):
    model = sample.rows.values.to(u.mm) + Quantity([5] * u.mm, uncertainty=2)
    b = replace(sample, rows=replace(sample.rows, values=model))
    residual = combine(sample, b, weights=(1, -1))
    q = residual.rows.values
    assert q.nominal.units == u.m
    np.testing.assert_allclose(q.nominal.magnitude, [-0.005], atol=1e-15, rtol=0)
    np.testing.assert_allclose(q.uncertainty.std.m_as(u.mm), [2], atol=1e-15, rtol=0)


def test_derivative_availability(sample):
    v = VectorSamples(sample.sites, (sample.rows,) * 3, "XYZ")
    j = TensorSamples(
        sample.sites,
        (replace(sample.rows, values=sample.rows.values / (1 * u.m)),) * 9,
        "XYZ",
    )
    field = VectorDerivatives(v, j)
    diff = combine(field, field, weights=[-2, 2])
    assert diff.samples.components[2].values.uncertainty.std.magnitude[0] == 0
    assert diff.jacobian.components[4].values.uncertainty.std.magnitude[0] == 0
    g = VectorSamples(sample.sites, j.components[:3], "XYZ")
    a = ScalarDerivatives(sample, g)
    b = ScalarDerivatives(sample)
    assert combine(a, b).gradient is None
    assert (
        combine(a, b, weights=[2, 0]).gradient.components[1].values.nominal.magnitude[0]
        == 4
    )
    with pytest.raises(ValueError, match="frame"):
        combine(v, replace(v, frame="other"))


def test_metadata_and_weight_rejection(sample):
    for bad in (
        replace(sample, sites=FieldSites(sample.sites.points)),
        replace(sample, rows=sample.rows.with_mask([True])),
        replace(sample, rows=replace(sample.rows, values=Quantity.exact([1] * u.s))),
    ):
        with pytest.raises((ValueError, TypeError)):
            combine(sample, bad)
    for weights in (b"1", [True], [np.nan], [1, 2], np.ma.array([1]), [2] * u.m):
        with pytest.raises((ValueError, TypeError)):
            combine(sample, weights=weights)


def test_small_term_survives_cancelling_backgrounds(sample):
    y = combine(sample, sample, sample, weights=[1e18, 1, -1e18])
    assert y.rows.values.nominal.magnitude[0] == 2
    assert (y.rows.values - sample.rows.values).uncertainty.std.magnitude[0] == 0
