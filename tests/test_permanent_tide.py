"""Independent P2, spherical displacement and convention controls."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.earth import permanent_tide, tide_c20, tide_corrections
from thegeodesy.fields import FieldSites
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import radial_gravity
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

A = 6378137
E = Ellipsoid("sphere", "Earth", A * u.m, 0)
PARAM = dict(h2=0.6, k2=0.3, l2=0.08, gravity=10 * u.m / u.s**2)
V = np.array([0.9722, 0.24305, 0.24305, -1.9444])
PHI = np.array([0, 30, -30, 90]) * u.deg


def test_direct_cartesian():
    epoch = Epoch(2451545, scale="tt")
    r = Quantity(A * u.m, uncertainty=2)
    points = {
        str(i): Site(
            "A",
            Position.from_spherical(
                phi, 0 * u.deg, r, ellipsoid=E, frame="F", epoch=epoch
            ),
        )
        for i, phi in enumerate(PHI)
    }
    points["high"] = Site("B", Position([2 * A, 0, 0] * u.m, E, "F", epoch))
    f = permanent_tide(FieldSites(points))
    y = radial_gravity(f)
    np.testing.assert_allclose(
        y.potential.values.nominal.magnitude, [*V, 4 * V[0]], rtol=3e-15
    )
    np.testing.assert_allclose(
        y.inward.values.nominal.magnitude,
        [-2 * v / A for v in (*V, 2 * V[0])],
        rtol=4e-15,
    )
    np.testing.assert_allclose(
        y.potential.values.covariance(r).magnitude, [*(8 * V / A), 0], rtol=4e-15
    )
    h = np.array([c.values.nominal.magnitude[0] for c in f.hessian.components]).reshape(
        3, 3
    )
    np.testing.assert_allclose(h, np.diag([1, 1, -2]) * 1.9444 / A**2, rtol=2e-15)


def test_surface_response():
    full = tide_corrections(
        PHI,
        A * u.m,
        source="tide-free",
        target="mean tide",
        gravimetric_factor=1.1563,
        **PARAM,
    )
    np.testing.assert_allclose(
        full.deformation_potential.magnitude, 0.3 * V, rtol=3e-15
    )
    np.testing.assert_allclose(full.gravity.magnitude, -2 * V / A * 1.1563, rtol=3e-15)
    north = -2.9166 * np.sqrt(3) / 2 * 0.08 / 10
    np.testing.assert_allclose(full.north.magnitude, [0, north, -north, 0], rtol=3e-15)
    np.testing.assert_allclose(full.radial.magnitude, 0.6 * V / 10, rtol=3e-15)
    np.testing.assert_allclose(
        full.physical_height.magnitude, -0.7 * V / 10, rtol=3e-15
    )
    np.testing.assert_allclose(full.geoid.magnitude, 1.3 * V / 10, rtol=3e-15)
    np.testing.assert_allclose(
        full.tilt.magnitude, full.north.magnitude * 0.7 / 0.08 / A, rtol=2e-15
    )


def test_tide_system_differences():
    def change(source, target):
        return tide_corrections(PHI, A * u.m, source=source, target=target, **PARAM)

    direct = change("zero-tide", "mean-tide")
    np.testing.assert_allclose(direct.gravity.magnitude, -2 * V / A, rtol=3e-15)
    np.testing.assert_allclose(direct.physical_height.magnitude, -V / 10, rtol=3e-15)
    np.testing.assert_array_equal(direct.radial.magnitude, 0)
    for x, y, z in zip(
        direct,
        change("tide-free", "zero-tide"),
        change("mean-tide", "tide-free"),
        strict=True,
    ):
        np.testing.assert_allclose((x + y).magnitude, -z.magnitude, rtol=2e-15)
    for q in change("mean-tide", "mean-tide"):
        np.testing.assert_array_equal(q.magnitude, 0)
    with pytest.raises(ValueError):
        change("unknown", "tide-free")


def test_normal_projection_and_c20():
    c = tide_corrections(
        30 * u.deg,
        A * u.m,
        normal_latitude=31 * u.deg,
        source="zero-tide",
        target="mean-tide",
        **PARAM,
    )
    # Project radial and meridional derivatives onto the tilted normal.
    dphi = -2.9166 * np.sqrt(3) / 2
    expected = -(2 * V[1] * np.cos(np.deg2rad(1)) + dphi * np.sin(np.deg2rad(1))) / A
    np.testing.assert_allclose(c.gravity.magnitude, expected, rtol=3e-15)
    params = dict(
        amplitude=-1.9444 / np.sqrt(5) * u.m**2 / u.s**2,
        gm=3.986004418e14 * u.m**3 / u.s**2,
    )
    delta = tide_c20(reference_radius=A * u.m, **params)
    assert delta == pytest.approx(-4.2e-9, rel=0.002, abs=0)
    assert tide_c20(reference_radius=2 * A * u.m, **params) == pytest.approx(
        8 * delta, rel=1e-15, abs=0
    )
    with pytest.raises(ValueError):
        tide_c20(reference_radius=A * u.m, k20=False, **params)


def test_parameter_shapes_and_units():
    params = dict(
        source="tide-free", target="mean-tide", latitude=PHI, radius=A * u.m, **PARAM
    )
    scaled = tide_corrections(
        **params, amplitude=-2 * 1.9444 / np.sqrt(5) * u.m**2 / u.s**2
    )
    for a, b in zip(scaled, tide_corrections(**params), strict=True):
        np.testing.assert_allclose(a.magnitude, 2 * b.magnitude, rtol=3e-15)
    for bad in (
        dict(radius=[1, 2] * u.m),
        dict(latitude=30),
        dict(gravity=-1 * u.m / u.s**2),
        dict(l2=np.nan),
        dict(k2=True),
        dict(amplitude=1 * u.m),
    ):
        with pytest.raises((ValueError, TypeError)):
            tide_corrections(**(params | bad))


def test_zero_surface_potential_excludes_radial_deformation():
    phi = np.arcsin(1 / np.sqrt(3))
    common = dict(
        latitude=phi * u.rad,
        radius=A * u.m,
        normal_latitude=(phi + 0.003) * u.rad,
        source="tide-free",
        target="zero-tide",
        h2=0.6,
        l2=0,
        gravity=10 * u.m / u.s**2,
    )
    assert abs(tide_corrections(k2=0, **common).gravity.magnitude) < 1e-21
    expected = 0.3 * 2.9166 * np.sin(2 * phi) * np.sin(0.003) / A
    assert tide_corrections(k2=0.3, **common).gravity.magnitude == pytest.approx(
        expected, abs=1e-21
    )


def test_dated_cartesian_gradient():
    from thegeodesy.earth.permanent import permanent_tide_amplitude

    points = {}
    expected = []
    days = []
    b = A * (1 - 1 / 298.257223563)
    for day, primary in [(2451545, -2.9166), (2488070, -2.9175)]:
        for x, z in [(A, 0), (0, -b)]:
            days.append(day)
            position = Position([x, 0, z] * u.m, E, "F", Epoch(day, scale="tt"))
            points[str(len(points))] = Site("A", position)
            expected.append(np.array([-2 * x, 0, 4 * z]) * primary / (3 * 6378136.3**2))
    amplitude = permanent_tide_amplitude(
        Epoch(days, scale="tt"), normalisation="4pi", reference_radius=A * u.m
    )
    field = permanent_tide(FieldSites(points), amplitude=amplitude)
    gradient = np.column_stack(
        [
            component.values.nominal.m_as(u.m / u.s**2)
            for component in field.gradient.components
        ]
    )
    np.testing.assert_allclose(gradient, expected, rtol=0, atol=2e-21)
