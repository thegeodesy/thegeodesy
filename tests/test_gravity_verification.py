"""Survey-scale checks against public numerical interfaces."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.gravity import GRS80, normal_gravity, vertical_gradient, zonal_potential
from thegeodesy.metrology import Quantity


def test_large_paired_survey_keeps_sparse_support_and_order():
    n = 300_000
    lat = np.linspace(-80, 80, n) * u.deg
    z = (np.arange(n) % 9000) * u.m
    local = Quantity(z, uncertainty=0.05)
    common = Quantity(0 * u.m, uncertainty=0.02)

    g = normal_gravity(lat, ellipsoidal_height=local + common, law="latitude")

    assert g.nominal.shape == (n,)
    assert sorted((r.shape, r.nnz) for r in g.responses.values()) == [
        ((n, 1), n),
        ((n, n), n),
    ]
    rows = [n - 1, 1, 113, 1, 0]
    sub = g[rows]
    assert_array_equal(
        sub.nominal.magnitude,
        normal_gravity(lat[rows], ellipsoidal_height=z[rows], law="latitude").magnitude,
    )
    slopes = vertical_gradient(
        lat[rows], ellipsoidal_height=z[rows], law="latitude"
    ).m_as(u.s**-2)
    expected = np.outer(slopes, slopes) * (
        0.02**2 + 0.05**2 * np.equal.outer(rows, rows)
    )
    assert_allclose(
        sub.covariance(sub).m_as(u.m**2 / u.s**4), expected, rtol=3e-15, atol=0
    )


def test_closed_gravity_from_cartesian_potential_differences():
    # Test the gradient in x,z directly with no confocal conversion.
    phi = np.linspace(-89, 89, 101) * u.deg
    height = np.linspace(-400, 11000, 101) * u.m
    s, c = np.sin(phi.m_as(u.rad)), np.cos(phi.m_as(u.rad))
    n = GRS80.a.m_as(u.m) / np.sqrt(1 - GRS80.e2 * s * s)
    x = (n + height.m_as(u.m)) * c
    z = (n * (1 - GRS80.e2) + height.m_as(u.m)) * s

    def potential(x, z):
        return zonal_potential(
            np.arctan2(z, x) * u.rad, np.hypot(x, z) * u.m, degree=20
        ).m_as(u.m**2 / u.s**2)

    def derivative(dx, dz):
        # Fourth-order centred difference with a 1 km step. Binary64
        # cancellation costs about 1e-11 m/s² at terrestrial potentials.
        return (
            potential(x - 2 * dx, z - 2 * dz)
            - 8 * potential(x - dx, z - dz)
            + 8 * potential(x + dx, z + dz)
            - potential(x + 2 * dx, z + 2 * dz)
        ) / 12000

    expected = np.hypot(derivative(1000, 0), derivative(0, 1000))
    result = normal_gravity(phi, ellipsoidal_height=height)
    assert_allclose(result.m_as(u.m / u.s**2), expected, atol=5e-11, rtol=0)
