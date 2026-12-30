"""Analytical monopole and Cartesian dipole controls for gravity functionals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid, geocentric_to_geodetic
from thegeodesy.gravity import (
    DisturbingFunctionals,
    HarmonicField,
    disturbing_functionals,
    harmonic_field,
)
from thegeodesy.numerics import Harmonics

G = u.m / u.s**2
V = u.m**2 / u.s**2
FIELD = HarmonicField(6 * V, -1e-6 * G, 0 * G, 0 * G)
SITE = dict(radius=6000 * u.km, normal_gravity=10 * G, tilt=0 * u.deg)


def test_monopole_and_height_offset():
    # T = q/r, q = 36 000 000 m³/s². The offset is not part of T
    # and must not enter either gravity functional.
    result = disturbing_functionals(FIELD, **SITE, potential_offset=-1 * V)
    assert isinstance(result, DisturbingFunctionals)
    assert result.spherical_disturbance == 1e-6 * G
    assert result.spherical_anomaly == -1e-6 * G
    assert result.height_anomaly == 0.5 * u.m
    assert result.deflection == 0 * u.rad
    assert all(value.shape == () for value in result)


@pytest.mark.parametrize("scale", [1, 2])
def test_off_axis_dipole_in_two_harmonic_bases(scale):
    # One fully normalised C11 gives T=A*x/r³. Differentiate it in
    # Cartesian coordinates, then project directly onto geodetic axes.
    # Doubling GM and halving the expansion radius must preserve A.
    psi, lon, tilt = np.deg2rad([32, 51, 0.18])
    phi = psi + tilt
    r = 6_500_000
    coefficient = 1e-6
    field = harmonic_field(
        Harmonics([0, 0, coefficient], [0, 0, 0]),
        psi * u.rad,
        lon * u.rad,
        r * u.m,
        gm=4e14 * scale * u.m**3 / u.s**2,
        reference_radius=6400 / scale * u.km,
    )
    result = disturbing_functionals(
        field,
        radius=r * u.m,
        normal_gravity=1000 * u.Gal,
        tilt=tilt * u.rad,
        potential_offset=0 * V,
    )

    A = np.sqrt(3) * 4e14 * 6.4e6 * coefficient
    radial = np.array(
        [np.cos(psi) * np.cos(lon), np.cos(psi) * np.sin(lon), np.sin(psi)]
    )
    north = np.array(
        [-np.sin(phi) * np.cos(lon), -np.sin(phi) * np.sin(lon), np.cos(phi)]
    )
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    gradient = A / r**3 * (np.array([1, 0, 0]) - 3 * radial[0] * radial)
    expected = np.array([-gradient @ north, -gradient @ east]) / 10

    # Allow 16 eps for synthesis, trigonometry and projections. For a
    # dipole the anomaly vanishes, so scale its bound by the disturbance.
    tol = 16 * np.finfo(float).eps
    inward = -gradient @ radial
    assert_allclose(result.spherical_disturbance.m_as(G), inward, rtol=tol)
    assert_allclose(result.spherical_anomaly.m_as(G), 0, atol=tol * abs(inward))
    assert_allclose(
        result.height_anomaly.m_as(u.m), A * radial[0] / r**2 / 10, rtol=tol
    )
    assert_allclose(result.north_deflection.m_as(u.rad), expected[0], rtol=tol)
    assert_allclose(result.east_deflection.m_as(u.rad), expected[1], rtol=tol)
    assert_allclose(result.deflection.m_as(u.rad), np.linalg.norm(expected), rtol=tol)
    assert result.spherical_disturbance != field.magnitude


def test_radial_field_projects_onto_the_ellipsoid_north_axis():
    # (8, 4.8) lies on x²/100 + z²/64 = 1. The surface gradient
    # points along (16, 15), so geodetic north is parallel to (-15, 16).
    body = Ellipsoid("Synthetic", "Test", 10 * u.m, 0.2)
    radius = np.hypot(8, 4.8) * u.m
    point = geocentric_to_geodetic(
        np.arctan2(4.8, 8) * u.rad, 0 * u.deg, radius, ellipsoid=body
    )
    result = disturbing_functionals(
        FIELD,
        radius=radius,
        normal_gravity=10 * G,
        tilt=point.tilt,
        potential_offset=0 * V,
    )

    projection = (-15 * 8 + 16 * 4.8) / (np.hypot(15, 16) * np.hypot(8, 4.8))
    # The inverse coordinate residual can reach 16 eps of the body
    # radius. Allow twice that angular error on the 1e-7 rad signal.
    assert_allclose(
        result.north_deflection.m_as(u.rad),
        1e-7 * projection,
        rtol=0,
        atol=32 * np.finfo(float).eps * 1e-7,
    )
    assert result.east_deflection == 0 * u.rad


def test_spherical_components_in_mixed_units_and_paired_arrays():
    # A nonzero transverse component distinguishes radial and total gravity.
    field = HarmonicField(
        0.006 * u.km * u.m / u.s**2, -100 * u.uGal, 2 * u.mGal, -1 * u.mGal
    )
    angles = np.array([[0, 100, -100], [5, -5, 0]]) * u.grad
    options = dict(SITE, tilt=angles, potential_offset=4 * V)
    result = disturbing_functionals(field, **options)
    assert all(value.shape == (2, 3) for value in result)
    for idx in np.ndindex(angles.shape):
        single = disturbing_functionals(field, **dict(options, tilt=angles[idx]))
        for array, value in zip(result, single, strict=True):
            assert array[idx].units == value.units
            assert_allclose(array[idx].magnitude, value.magnitude, rtol=2e-15)

    assert_array_equal(result.height_anomaly.m_as(u.m), np.ones((2, 3)))
    assert_allclose(result.east_deflection.m_as(u.rad), 1e-6, rtol=1e-15)
    assert_allclose(
        result.north_deflection.m_as(u.rad)[0], [-2e-6, -1e-7, 1e-7], rtol=1e-15
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(radius=0 * u.m),
        dict(normal_gravity=-1 * G),
        dict(tilt=90.01 * u.deg),
        dict(tilt=1 * u.dimensionless),
        dict(radius=[1, 2] * u.m, tilt=[1] * u.rad),
        dict(potential_offset=[] * V),
        dict(potential_offset=1 * G),
        dict(field=FIELD._replace(east=1 * G / u.rad)),
        dict(field=FIELD._replace(north=np.nan * G)),
        dict(
            field=FIELD._replace(potential=u.Quantity(np.ma.array([1], mask=True), V))
        ),
    ],
)
def test_invalid_field_or_site(change):
    options = dict(field=FIELD, **SITE, potential_offset=0 * V)
    with pytest.raises(ValueError):
        disturbing_functionals(**(options | change))


def test_require_field_units_and_explicit_offset():
    with pytest.raises(TypeError, match="HarmonicField"):
        disturbing_functionals(tuple(FIELD), **SITE, potential_offset=0 * V)
    with pytest.raises(TypeError):
        disturbing_functionals(FIELD, **SITE, potential_offset=0)
    with pytest.raises(TypeError, match="potential_offset"):
        disturbing_functionals(FIELD, **SITE)


def test_unrepresentable_height_fails_explicitly():
    site = dict(SITE, normal_gravity=np.finfo(float).tiny * G)
    with pytest.raises(FloatingPointError):
        disturbing_functionals(FIELD, **site, potential_offset=0 * V)
