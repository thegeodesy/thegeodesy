"""Physical ring checks against paired evaluations and Cartesian polynomials."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import evaluate_harmonic_rings, evaluate_harmonics
from thegeodesy.numerics import Harmonics, harmonic_size

A = 6378137.0
F = 1 / 298.257223563
GM = 3.986004418e14
KW = dict(
    ellipsoid=Ellipsoid("test", "Earth", A * u.m, F),
    gm=GM * u.m**3 / u.s**2,
    reference_radius=A * u.m,
    omega=7.292115e-5 * u.rad / u.s,
)


def test_degree_360_grid_and_frames():
    # Deterministic degree360 spectrum, not a model of Earth.
    rng = np.random.default_rng(544)
    n = np.repeat(np.arange(361), np.arange(1, 362))
    c, s = rng.normal(size=(2, harmonic_size(360))) * 1e-5 / (n + 1) ** 2
    c[0] = 1
    # Non-negligible aliased high modes, including the final order.
    c[-1], s[-2] = 2e-5, -3e-5
    s[np.arange(361) * np.arange(1, 362) // 2] = 0
    model = Harmonics(c, s)
    phi = np.linspace(-90, 90, 7)
    lam = -179.875 + np.arange(360)
    g = evaluate_harmonic_rings(
        model, phi * u.deg, lam * u.deg, 500 * u.m, **KW, block_size=3
    )
    t = np.deg2rad(phi)
    N = A / np.sqrt(1 - F * (2 - F) * np.sin(t) ** 2)
    z = (N * (1 - F) ** 2 + 500) * np.sin(t)
    p = (N + 500) * np.cos(t)
    psi = np.arctan2(z, p)
    r = np.hypot(z, p)
    assert_allclose(g.radius.magnitude[:, 0], r, rtol=2e-15)
    assert_allclose(g.latitude.magnitude[:, 0], psi, atol=2e-15)
    paired = evaluate_harmonics(
        model,
        psi[:, None] * u.rad,
        lam[None, :] * u.deg,
        r[:, None] * u.m,
        **{k: v for k, v in KW.items() if k != "ellipsoid"},
        quantities=("potential", "vector", "radial_second"),
    )
    for value, expected, atol in zip(
        g.field, paired.field, (2e-6, 3e-11, 3e-11, 3e-11, 3e-17), strict=True
    ):
        assert_allclose(value.magnitude, expected.magnitude, rtol=3e-12, atol=atol)
    assert_allclose(
        g.field.magnitude.magnitude, paired.field.magnitude.magnitude, rtol=3e-12
    )
    assert_allclose(
        g.cartesian.magnitude, paired.cartesian.magnitude, rtol=3e-12, atol=3e-11
    )
    assert_allclose(
        np.linalg.norm([q.magnitude for q in g.normal_components], axis=0),
        g.field.magnitude.magnitude,
        rtol=3e-15,
    )


def test_monopole_and_dipole_independent():
    phi = np.array([-90.0, 0.0, 39.0, 90.0])
    lon = np.array([-179.875, -59.875, 60.125, 180.125])
    h = np.array([-2.0, 500.0, 500.000001, 500.0])
    # C11 P11 cos(lambda) = sqrt(3) x/r C11.
    model = Harmonics([1, 0, 0.1], [0, 0, 0])
    g = evaluate_harmonic_rings(model, phi * u.deg, lon * u.deg, h * u.m, **KW)
    lat = g.latitude.magnitude
    lam = g.longitude.magnitude
    r = g.radius.magnitude
    cos = np.where(abs(lat) == np.pi / 2, 0, np.cos(lat))
    xyz = r[..., None] * np.stack(
        (cos * np.cos(lam), cos * np.sin(lam), np.sin(lat)), axis=-1
    )
    k = GM * A * np.sqrt(3) * 0.1
    x = xyz[..., 0]
    omega = KW["omega"].magnitude
    e = np.array([1, 0, 0])
    expected_v = (
        GM / r + k * x / r**3 + 0.5 * omega**2 * (xyz[..., 0] ** 2 + xyz[..., 1] ** 2)
    )
    grad = (
        -GM * xyz / r[..., None] ** 3
        + k * (e / r[..., None] ** 3 - 3 * x[..., None] * xyz / r[..., None] ** 5)
        + omega**2 * xyz * np.array([1, 1, 0])
    )
    expected_rr = 2 * GM / r**3 + 6 * k * x / r**5 + omega**2 * cos**2
    assert_allclose(g.field.potential.magnitude, expected_v, rtol=4e-15)
    assert_allclose(g.cartesian.magnitude, grad, rtol=3e-14, atol=2e-14)
    assert_allclose(g.field.radial_second.magnitude, expected_rr, rtol=4e-15)
    normal = np.stack(
        (
            np.cos(np.deg2rad(phi))[:, None] * np.cos(lam),
            np.cos(np.deg2rad(phi))[:, None] * np.sin(lam),
            np.broadcast_to(np.sin(np.deg2rad(phi))[:, None], r.shape),
        ),
        axis=-1,
    )
    assert_allclose(
        g.normal_components[0].magnitude, np.sum(grad * normal, axis=-1), rtol=4e-15
    )
    assert_allclose(
        g.field.potential.magnitude[:, 0],
        g.field.potential.magnitude[:, -1],
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="per-ring"):
        evaluate_harmonic_rings(
            model, phi * u.deg, lon * u.deg, np.zeros((4, 4)) * u.m, **KW
        )


def test_tiny_height_difference_not_grouped():
    h = np.array([500.0, 500.000001])
    g = evaluate_harmonic_rings(
        Harmonics([1], [0]), [32, 32] * u.deg, [0] * u.deg, h * u.m, **KW
    )
    assert g.radius.magnitude[0, 0] != g.radius.magnitude[1, 0]
    assert g.field.potential.magnitude[0, 0] != g.field.potential.magnitude[1, 0]
    # Matching an independent two-point evaluation with no rounded reuse.
    paired = evaluate_harmonics(
        Harmonics([1], [0]),
        g.latitude,
        g.longitude,
        g.radius,
        **{k: v for k, v in KW.items() if k != "ellipsoid"},
        quantities=("potential", "vector", "radial_second"),
    )
    assert_allclose(
        g.field.potential.magnitude, paired.field.potential.magnitude, rtol=3e-15
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_scaled_ring_degree_factors(sign):
    # 2**(+/-1200) lies outside binary64, but the product with C and S
    # is 2**(+/-600). Compare the sectorial amplitudes at longitude zero.
    from math import comb

    n = 150
    c, s = np.zeros((2, harmonic_size(n)))
    c[-1], s[-1] = 2.0 ** (-600 * sign), -(2.0 ** (-600 * sign))
    parameters = dict(
        ellipsoid=Ellipsoid("sphere", "Earth", 1 * u.m, 0),
        gm=1 * u.m**3 / u.s**2,
        reference_radius=2.0 ** (8 * sign) * u.m,
    )
    grid = evaluate_harmonic_rings(
        Harmonics(c, s), [0] * u.rad, [0] * u.rad, 0 * u.m, **parameters
    )

    diagonal = np.sqrt(2 * (2 * n + 1) * comb(2 * n, n) / 4**n)
    potential = diagonal * 2.0 ** (600 * sign)
    expected = np.array([1, -(n + 1), 0, -n, (n + 1) * (n + 2)]) * potential
    # Allow several binary64 roundings per degree in the sectorial product.
    assert_allclose(
        [q.magnitude.item() for q in grid.field], expected, rtol=2e-13, atol=0
    )


def test_rotation_at_poles_is_exactly_zero():
    # No centrifugal terms on the axis, even when squaring the unprojected
    # angular speed first would overflow.
    grid = evaluate_harmonic_rings(
        Harmonics([0], [0]),
        [-90, 90] * u.deg,
        [0] * u.rad,
        0 * u.m,
        **(KW | {"omega": 1e160 * u.rad / u.s}),
    )
    for value in grid.field:
        assert np.all(value.magnitude == 0)


def test_tiny_first_order_survives_fourier_halving():
    step = np.nextafter(0.0, 1.0)
    model = Harmonics([0, 0, step], [0, 0, 0])
    # At the equator P11 = sqrt(3). The potential at r = 1 m
    # rounds to one binary64 step and the second ring reaches zero.
    grid = evaluate_harmonic_rings(
        model,
        [0, 0] * u.rad,
        [0] * u.rad,
        [0, 2] * u.m,
        ellipsoid=Ellipsoid("sphere", "Earth", 1 * u.m, 0),
        gm=0.65 * u.m**3 / u.s**2,
        reference_radius=1 * u.m,
    )
    np.testing.assert_array_equal(grid.field.potential.magnitude[:, 0], [step, 0])
