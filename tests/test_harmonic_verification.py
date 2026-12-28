"""End-to-end high-degree and workspace controls for harmonic synthesis."""

from math import comb

import numpy as np

from thegeodesy import u
from thegeodesy.gravity import harmonic_field
from thegeodesy.numerics import (
    Harmonics,
    analysis,
    gauss_legendre_grid,
    grid_adjoint,
    grid_synthesis,
    harmonic_size,
    synthesis,
)


def test_highest_sectoral_with_radial_continuation():
    # Independent closed form for P_nn using the central binomial
    # coefficient. Include radii both inside and outside the sphere.
    n = 2190
    c = np.zeros(harmonic_size(n))
    c[-1] = 1.0
    field = Harmonics(c, np.zeros_like(c))
    phi = np.array([0.0, -0.015, 0.04, 0.0])
    lam = np.array([0.0, -0.64, 0.19, 0.0])
    r = np.array([1.0, 0.999, 1.002, 1.001]) * 6400000.0
    p = np.sqrt(2 * (2 * n + 1) * (comb(2 * n, n) / 4**n)) * np.cos(phi) ** n
    scale = 4.096e14 / r * (6400000 / r) ** n * p

    actual = harmonic_field(
        field,
        phi * u.rad,
        lam * u.rad,
        r * u.m,
        gm=4.096e14 * u.m**3 / u.s**2,
        reference_radius=6400 * u.km,
        block_size=2,
    )

    V = scale * np.cos(n * lam)
    expected = [
        V,
        -(n + 1) * V / r,
        -n * V * np.tan(phi) / r,
        -n * scale * np.sin(n * lam) / (r * np.cos(phi)),
    ]
    # Several roundings per degree in both the recurrence and phase.
    units = [u.m**2 / u.s**2] + [u.m / u.s**2] * 3
    for output, reference, unit in zip(actual, expected, units, strict=True):
        np.testing.assert_allclose(
            output.m_as(unit), reference, atol=0.0, rtol=8 * n * np.finfo(float).eps
        )


def test_dense_grid_and_point_consistency():
    n = 240
    rng = np.random.default_rng(72)
    c, s = rng.normal(size=(2, harmonic_size(n))) / (n + 1)
    k = np.arange(n + 1)
    s[k * (k + 1) // 2] = 0
    field = Harmonics(c, s)
    lat, lon, _ = gauss_legendre_grid(n, origin=-1.3)
    i = np.array([240, 0, 55, 55, 163, 121, 1])
    j = np.array([480, 91, 0, 0, 178, 257, 19])

    grid = grid_synthesis(field, lat, lon)
    values = synthesis(field, lat[i], lon[j], block_size=3)
    recovered = analysis(grid, n, lat, lon)
    y = rng.normal(size=grid.shape)
    transposed = grid_adjoint(y, n, lat, lon)

    np.testing.assert_allclose(values, grid[i, j], rtol=0, atol=2e-12)
    # Zonal endpoint slopes grow as n(n+1)/2. Allow for rounding
    # the quadrature nodes and forming Gauss-Legendre weights.
    atol = np.finfo(float).eps * n * (n + 1)
    for a, b in [(c, recovered.cosine), (s, recovered.sine)]:
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)
    defect = np.sum(grid * y) - (c @ transposed.cosine + s @ transposed.sine)
    assert abs(defect) < 2e-13 * np.linalg.norm(grid) * np.linalg.norm(y)
