"""Site order, repeat visits and the radial derivative on the rotation axis."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch, Interval

E = Ellipsoid("sphere", "test", 6 * u.km, 0)
T = Epoch(2451545, scale="tt")


def site(xyz, epoch=T, ellipsoid=E, frame="F"):
    return Site("pier", Position(xyz, ellipsoid, frame, epoch))


@pytest.mark.parametrize("sign", [-1, 1])
def test_cartesian_order_and_pole(sign):
    xyz = Quantity([0, 0, sign * 6000] * u.m, uncertainty=[1, 1, 2])
    points = {"two": site(xyz, T + Interval(1)), "one": site(xyz)}
    sites = FieldSites(points)
    points.clear()

    assert sites.ids == ("two", "one")
    assert sites.epochs == (T + Interval(1), T)
    assert sites.frame == "F"
    assert sites.body == "test"
    np.testing.assert_array_equal(sites.xyz.nominal.m_as(u.m), [0, 0, sign * 6000] * 2)
    np.testing.assert_array_equal(sites.radii.nominal.m_as(u.m), [6000, 6000])
    np.testing.assert_array_equal(
        sites.radii.covariance(xyz).m_as(u.m**2), [[0, 0, 4 * sign]] * 2
    )
    assert (sites.xyz[2] - sites.xyz[5]).uncertainty.std.magnitude == 0
    with pytest.raises(TypeError):
        sites.points["a"] = site(xyz)


def test_site_references():
    xyz = [3, 4, 0] * u.km
    a = site(xyz)
    assert FieldSites({"a": a}).radii.nominal.m_as(u.m)[0] == pytest.approx(5000)
    for bad in ({"a": None}, {}, {" ": a}, {5: a}, [a]):
        with pytest.raises((ValueError, TypeError)):
            FieldSites(bad)

    for b in (
        site(xyz, frame="G"),
        site(xyz, ellipsoid=Ellipsoid("e", "other", 6 * u.km, 0)),
        site(xyz, ellipsoid=Ellipsoid("e", "test", 7 * u.km, 0)),
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            FieldSites({"a": a, "b": b})


def test_unresolved_transverse_error_on_negative_axis():
    x = Quantity(-6000 * u.m, uncertainty=2)
    unknown = Quantity(0 * u.m)
    xyz = Quantity.stack([x, unknown, unknown])
    r = FieldSites({"a": site(xyz)}).radii[0]
    assert not r.uncertainty.missing
    assert (r + x).uncertainty.std.magnitude == 0
