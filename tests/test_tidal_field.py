"""Angular and Cartesian controls for the direct tide."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.fields import FieldSites, ScalarDerivatives
from thegeodesy.geometry import Ellipsoid, Position, Site
from thegeodesy.gravity import TidalField, degree_two_tide, sample_tide
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch

GM = u.m**3 / u.s**2
SOURCE = ([100, 0, 0] * u.m, 1e6 * GM)
ORDERS = ("zonal", "tesseral", "sectorial")
# Allow rounding in trigonometry, conversions and a few short dot products.
TOL = 32 * np.finfo(float).eps


@pytest.mark.parametrize(
    "angles", [(0, 30, 0), (0, 0, 45), (45, 30, 0), (-35, 20, -60)]
)
def test_fixed_moon(angles):
    # Idealised spherical Earth and fixed Moon distance, no ephemeris.
    phi, dec, hour = np.deg2rad(angles)
    radius, distance, mu = 6371000, 384400000, 4.9028e12
    position = (
        radius
        * np.array(
            [np.cos(phi) * np.cos(hour), np.cos(phi) * np.sin(hour), np.sin(phi)]
        )
        * u.m
    )
    moon = distance * np.array([np.cos(dec), 0, np.sin(dec)]) * u.m
    bodies = {"Moon": (moon.to(u.km), (mu * GM).to(u.km**3 / u.s**2))}
    scale = mu * radius**2 / distance**3
    # Expand P2 of the zenith cosine in Fourier harmonics of hour angle.
    factors = [
        (3 * np.sin(phi) ** 2 - 1) * (3 * np.sin(dec) ** 2 - 1) / 4,
        0.75 * np.sin(2 * phi) * np.sin(2 * dec) * np.cos(hour),
        0.75 * (np.cos(phi) * np.cos(dec)) ** 2 * np.cos(2 * hour),
    ]
    for term, factor in zip(ORDERS, factors, strict=True):
        part = degree_two_tide(position, bodies, terms=(term,))
        assert part.terms == (term,)
        assert_allclose(
            part.potential.magnitude, scale * factor, rtol=0, atol=TOL * scale
        )

    field = degree_two_tide(position, bodies)
    cosine = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(hour)
    expected = scale * (3 * cosine**2 - 1) / 2
    assert_allclose(field.potential.magnitude, expected, rtol=0, atol=TOL * scale)
    radial = field.gradient.magnitude @ (position.magnitude / radius)
    assert_allclose(
        radial, 2 * expected / radius, rtol=0, atol=2 * TOL * scale / radius
    )


def test_off_axis_and_rotation():
    # In metres V = (3(2x-3y+6z)^2 - 49(x²+y²+z²))/2.
    x = np.array([1, 2, -1])
    source = np.array([20, -30, 60])
    gm = 49 * 70**3 * GM
    field = degree_two_tide(x * u.m, {"A": (source * u.m, gm)})

    assert isinstance(field, TidalField)
    assert field.terms == ORDERS
    assert field.position.units == u.m
    assert field.potential.units == u.m**2 / u.s**2
    assert field.gradient.units == u.m / u.s**2
    assert field.hessian.units == u.s**-2
    tensor = np.array([[-37, -18, 36], [-18, -22, -54], [36, -54, 59]])
    assert_allclose(field.potential.magnitude, 3, atol=TOL * 150, rtol=0)
    assert_allclose(field.gradient.magnitude, [-109, -8, -131], rtol=TOL)
    assert_allclose(field.hessian.magnitude, tensor, rtol=TOL)
    assert abs(np.trace(field.hessian.magnitude)) < TOL * 60

    rotation = np.array([[0.6, 0, 0.8], [0, 1, 0], [-0.8, 0, 0.6]])
    rotated = degree_two_tide(
        (rotation @ x) * u.m, {"A": ((rotation @ source) * u.m, gm)}
    )
    assert_allclose(rotated.potential.magnitude, 3, atol=TOL * 150, rtol=0)
    assert_allclose(
        rotated.gradient.magnitude,
        rotation @ field.gradient.magnitude,
        atol=TOL * 150,
        rtol=0,
    )
    assert_allclose(
        rotated.hessian.magnitude, rotation @ tensor @ rotation.T, atol=TOL * 60, rtol=0
    )


def test_poles_and_cancellation():
    positions = [[0, 0, -2], [0, 0, 0], [0, 0, 2]] * u.m
    polar = ([0, 0, 100] * u.m, 1e6 * GM)
    field = degree_two_tide(positions, {"A": polar})
    assert_array_equal(field.potential.magnitude, [4, 0, 4])
    assert_array_equal(field.gradient.magnitude, 2 * positions.magnitude)
    terms = ("sectorial", "tesseral")
    part = degree_two_tide(positions, {"A": polar}, terms=terms)
    assert part.terms == terms
    assert_array_equal(part.hessian.magnitude, 0)
    diagonal = degree_two_tide(positions, {"B": ([100] * 3 * u.m, 1e6 * GM)})
    assert_array_equal(np.diagonal(diagonal.hessian.magnitude, axis1=-2, axis2=-1), 0)


def test_grid_pairing_and_superposition():
    positions = np.arange(12).reshape(4, 3) * u.cm
    vectors = np.arange(1, 25).reshape(2, 4, 3) * u.km
    gm = 1e9 * GM
    result = degree_two_tide(positions, {"Z": SOURCE, "A": (vectors, gm)})
    assert tuple(result.contributions) == ("Z", "A")
    assert result.position.shape == (2, 4, 3)
    assert result.hessian.shape == (2, 4, 3, 3)
    for i, j in np.ndindex(2, 4):
        assert_array_equal(result.position[i, j].magnitude, positions[j].m_as(u.m))
        single = degree_two_tide(positions[j], {"A": (vectors[i, j], gm)})
        for attr in ("potential", "gradient", "hessian"):
            a, z = (
                getattr(result.contributions[k], attr).magnitude[i, j]
                for k in ("A", "Z")
            )
            assert_allclose(a, getattr(single, attr).magnitude, rtol=TOL)
            assert_allclose(
                getattr(result, attr).magnitude[i, j],
                a + z,
                rtol=TOL,
                atol=TOL * max(np.max(abs(a)), np.max(abs(z))),
            )


@pytest.mark.parametrize("terms", [(), ("bad",), ("zonal", "zonal"), "zonal", None])
def test_bad_terms(terms):
    with pytest.raises(ValueError):
        degree_two_tide([1, 2, 3] * u.m, {"A": SOURCE}, terms=terms)


@pytest.mark.parametrize(
    "bodies",
    [
        {},
        {"": SOURCE},
        {"A": ([0] * 3 * u.m, GM * 1)},
        {"A": ([1] * 2 * u.m, GM * 1)},
        {"A": ([1] * 3 * u.s, GM * 1)},
        {"A": ([1] * 3 * u.m, 1 * u.m)},
        {"A": ([1] * 3 * u.m, [1] * GM)},
        {"A": ([1] * 3 * u.m, -1 * GM)},
        {"A": ([1] * 3 * u.m, np.inf * GM)},
        {"A": (np.ones((4, 3)) * u.m, 1 * GM)},
    ],
)
def test_invalid_sources(bodies):
    with pytest.raises(ValueError):
        degree_two_tide(np.ones((2, 3)) * u.m, bodies)


@pytest.mark.parametrize(
    "position", [[1, 2] * u.m, [1, 2, np.nan] * u.m, [1, 2, 3j] * u.m, [1, 2, 3] * u.s]
)
def test_invalid_position(position):
    with pytest.raises(ValueError):
        degree_two_tide(position, {"A": SOURCE})


@pytest.mark.parametrize("distance", [1e-110, 1e110])
def test_unrepresentable_tensor(distance):
    # Even at the centre, the non-zero Hessian must fit in double precision.
    body = ([distance, 0, 0] * u.m, 1 * GM)
    with pytest.raises(FloatingPointError):
        degree_two_tide([0, 0, 0] * u.m, {"A": body})


def test_ordered_sites_and_shared_effects():
    ell = Ellipsoid("sphere", "test", 5 * u.m, 0)
    epoch = Epoch(2451545, scale="tt")
    x = Quantity([1, 2, 3] * u.m, uncertainty=[1, 2, 3])
    site = Site("pier", Position(x, ell, "F", epoch))
    sites = FieldSites({"second": site, "first": site})
    sources = {"A": ([[100, 0, 0], [0, 100, 0]] * u.m, 1e6 * GM)}
    field = sample_tide(sites, sources, body="test", frame="F")
    assert isinstance(field, ScalarDerivatives)
    assert field.samples.sites is sites
    assert field.samples.rows.ids == ("second", "first")
    values = field.samples.rows.values
    assert_array_equal(values.nominal.magnitude, [-5.5, -1])
    assert_array_equal(values.covariance(x).magnitude, [[2, -8, -27], [-1, 16, -27]])
    gx = field.gradient.components[0].values
    assert_array_equal(gx.covariance(x).magnitude, [[2, 0, 0], [-1, 0, 0]])
    xx = field.hessian.components[0].values
    assert_array_equal(xx.nominal.magnitude, [2, -1])
    assert_array_equal(xx.covariance(x).magnitude, 0)

    for body, frame in [("other", "F"), ("test", "G")]:
        with pytest.raises(ValueError):
            sample_tide(sites, sources, body=body, frame=frame)
    with pytest.raises(ValueError, match="per site"):
        sample_tide(
            sites, {"A": (np.ones((1, 3)) * u.m, 1 * GM)}, body="test", frame="F"
        )
    with pytest.raises(TypeError):
        sample_tide(sites, {"A": (x, 1 * GM)}, body="test", frame="F")


def test_scalar_site_source_and_order_selection():
    sphere = Ellipsoid("sphere", "test", 1 * u.m, 0)
    p = Position([1, 0, 0] * u.m, sphere, "F", Epoch(2451545, scale="tt"))
    sites = FieldSites({"a": Site("A", p), "b": Site("B", p)})
    field = sample_tide(
        sites, {"X": SOURCE}, body="test", frame="F", terms=("sectorial",)
    )
    assert_array_equal(field.samples.rows.values.nominal.magnitude, [0.75, 0.75])
    assert_array_equal(
        field.gradient.components[0].values.nominal.magnitude, [1.5, 1.5]
    )
    with pytest.raises(TypeError):
        sample_tide(
            sites,
            {"X": (SOURCE[0], Quantity(1e6 * GM, uncertainty=1))},
            body="test",
            frame="F",
        )
