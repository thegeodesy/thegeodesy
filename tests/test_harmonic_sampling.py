"""Analytic axial, equatorial and covariance controls for harmonic sampling."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import (
    evaluate_harmonics,
    monopole,
    radial_gravity,
    sample_harmonics,
)
from thegeodesy.metrology import Quantity
from thegeodesy.numerics import Harmonics
from thegeodesy.referencing import Epoch

R = 6000 * u.km
GM = 3.6e14 * u.m**3 / u.s**2
PARAM = dict(gm=GM, reference_radius=R)
DIPOLE = Harmonics(np.array([0, 1, 2]) / np.sqrt(3), np.array([0, 0, 3]) / np.sqrt(3))


def test_degree_one_axes():
    # V = GM a (2x + 3y + z)/r³. At the positive x and z axes
    # the gradient follows directly by differentiating this expression.
    f = evaluate_harmonics(
        DIPOLE, [0, 90] * u.deg, [0, 41] * u.deg, R, block_size=1, **PARAM
    )
    np.testing.assert_allclose(
        f.cartesian.magnitude, [[-40, 30, 10], [20, 30, -20]], rtol=2e-15
    )
    np.testing.assert_allclose(f.latitude_derivative.magnitude[0], 6e7, rtol=2e-15)
    np.testing.assert_allclose(f.longitude_derivative.magnitude, [18e7, 0], rtol=2e-15)
    grid = evaluate_harmonics(
        DIPOLE, [[0], [90]] * u.deg, [0, 12, 41] * u.deg, R, **PARAM
    )
    assert grid.cartesian.shape == (2, 3, 3)
    np.testing.assert_allclose(
        grid.cartesian.magnitude[1], [[20, 30, -20]] * 3, rtol=2e-15
    )
    assert np.all(grid.longitude_derivative.magnitude[1] == 0)


def test_monopole_on_repeated_visits():
    e = Ellipsoid("sphere", "test", R, 0)
    t = Epoch(2451545, scale="tt")
    xyz = Quantity([0, 0, -6e6] * u.m, uncertainty=[1, 1, 2])
    sites = FieldSites(
        dict.fromkeys(["b", "a"], Site("pier", Position(xyz, e, "F", t)))
    )
    gm = Quantity(GM, uncertainty=1e6)
    c = Harmonics([1], [0])
    values = sample_harmonics(c, sites, gm=gm, body="test", reference_radius=R)
    analytic = radial_gravity(monopole(sites, gm, body="test"))
    assert values.field.samples.sites is sites and values.field.gradient.frame == "F"
    assert values.field.hessian is None
    for got, ref in (
        (values.field.samples.rows, analytic.potential),
        (values.inward, analytic.inward),
        (values.magnitude, analytic.inward),
    ):
        assert got.ids == sites.ids
        np.testing.assert_allclose(
            got.values.nominal.magnitude, ref.values.nominal.magnitude, rtol=2e-15
        )
        for parameter in (xyz, gm):
            np.testing.assert_allclose(
                got.values.covariance(parameter).magnitude,
                ref.values.covariance(parameter).magnitude,
                rtol=5e-15,
            )
    with pytest.raises(ValueError, match="body"):
        sample_harmonics(c, sites, body="other", **PARAM)


def test_signed_modes_do_not_scale_rotation():
    centre = Harmonics([1], [0])
    e = Ellipsoid("sphere", "test", R, 0)
    p = Position([6000, 0, 0] * u.km, e, "F", Epoch(2451545, scale="tt"))
    s = FieldSites({"a": Site("pier", p)})
    scale = Quantity(0.0)
    f = sample_harmonics(
        centre,
        s,
        gm=(1 + scale) * GM,
        body="test",
        reference_radius=R,
        coefficient_modes=[(centre, -scale)],
        omega=1e-4 * u.rad / u.s,
    )

    for row in (
        f.field.samples.rows,
        *f.field.gradient.components,
        f.magnitude,
        f.inward,
    ):
        assert row.values.uncertainty.std.magnitude[0] == 0
    np.testing.assert_allclose(f.magnitude.values.nominal.magnitude, [9.94], rtol=2e-15)


def test_scalar_and_invalid_coordinates():
    scalar = evaluate_harmonics(DIPOLE, 0 * u.deg, 0 * u.deg, R, **PARAM)
    assert scalar.cartesian.shape == (3,)
    for bad in (0 * u.m, 91 * u.deg, u.Quantity(np.ma.array([30], mask=True), u.deg)):
        with pytest.raises((ValueError, TypeError)):
            evaluate_harmonics(DIPOLE, bad, 0 * u.deg, R, **PARAM)


@pytest.mark.parametrize(
    "xyz,mode",
    [
        ([0, 6000, 0], Harmonics([0, 0, 1], [0, 0, 0])),
        ([-6000, 0, 0], Harmonics([0, 0, 0], [0, 0, 1])),
    ],
)
def test_transverse_mode_on_equatorial_axes(xyz, mode):
    centre = Harmonics([1, 0, 0], [0, 0, 0])
    e = Ellipsoid("sphere", "test", R, 0)
    p = Position(xyz * u.km, e, "F", Epoch(2451545, scale="tt"))
    f = sample_harmonics(
        centre,
        FieldSites({"a": Site("pier", p)}),
        body="test",
        coefficient_modes=[(mode, Quantity(0.0))],
        **PARAM,
    )
    for row in (f.field.samples.rows, f.magnitude, f.inward):
        assert row.values.uncertainty.std.magnitude[0] == 0
    assert any(row.values.uncertainty.missing for row in f.field.gradient.components)


def test_near_axis_keeps_small_response():
    mode = Harmonics([0, 0, 1], [0, 0, 0])
    lam = np.nextafter(np.pi / 2, 0)
    f = evaluate_harmonics(mode, 0 * u.rad, lam * u.rad, R, **PARAM)
    assert f.field.potential.magnitude > 0
