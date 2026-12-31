"""Independent dense and nonlinear controls for signed grid sensitivities."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.fields import FieldGrid
from thegeodesy.geometry import Ellipsoid
from thegeodesy.gravity import (
    GridFieldResponse,
    HarmonicGridLinearisation,
    evaluate_harmonics,
)
from thegeodesy.numerics import Harmonics

A = 3.0
F = 0.1
GM = 7.0
R = 2.8
OMEGA = 0.2
E = Ellipsoid("test", "Earth", A * u.m, F)
KW = dict(gm=GM * u.m**3 / u.s**2, reference_radius=R * u.m, omega=OMEGA * u.rad / u.s)
BASE = np.array([1.0, 0.1, -0.2, 0.15])


def _harmonic(q):
    return Harmonics(q[:3], [0, 0, q[3]])


def _physical(coeff, phi, lon, h):
    # Independent Cartesian monopole + dipole on a flattened ellipsoid.
    phi, lon = np.broadcast_arrays(phi, lon)
    c, s = np.cos(phi), np.sin(phi)
    c = np.where(abs(phi) == np.pi / 2, 0, c)
    up = np.stack((c * np.cos(lon), c * np.sin(lon), s), axis=-1)
    north = np.stack((-s * np.cos(lon), -s * np.sin(lon), c), axis=-1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    prime = A / np.sqrt(1 - F * (2 - F) * s * s)
    xyz = (prime + h)[..., None] * up
    xyz[..., 2] -= prime * F * (2 - F) * s
    r = np.linalg.norm(xyz, axis=-1)
    k = GM * R * np.sqrt(3) * np.array([coeff[2], coeff[3], coeff[1]])
    dip = xyz @ k
    potential = (
        GM * coeff[0] / r
        + dip / r**3
        + 0.5 * OMEGA**2 * np.sum(xyz[..., :2] ** 2, axis=-1)
    )
    accel = (
        -GM * coeff[0] * xyz / r[..., None] ** 3
        + k / r[..., None] ** 3
        - 3 * dip[..., None] * xyz / r[..., None] ** 5
        + OMEGA**2 * xyz * np.array([1, 1, 0])
    )
    rr = (
        2 * GM * coeff[0] / r**3
        + 6 * dip / r**5
        + OMEGA**2 * np.sum(xyz[..., :2] ** 2, axis=-1) / r**2
    )
    return np.stack(
        (
            potential,
            np.sum(up * accel, axis=-1),
            np.sum(north * accel, axis=-1),
            np.sum(east * accel, axis=-1),
            rr,
            np.linalg.norm(accel, axis=-1),
        )
    )


def _array(response):
    return np.stack([q.magnitude for q in response if q is not None])


def _nominal(q, grid):
    f = evaluate_harmonics(
        _harmonic(q), grid, **KW, quantities=("potential", "vector", "radial_second")
    )
    return np.stack(
        [
            q.magnitude
            for q in (
                f.field.potential,
                *f.normal_components,
                f.field.radial_second,
                f.field.magnitude,
            )
        ]
    )


def test_dense_transpose_and_directional_derivatives():
    phi = np.array([0.4, -0.5])
    lon = np.array([0.23, 0.23 + 2 * np.pi / 3, 0.23 + 4 * np.pi / 3, 0.23 + 2 * np.pi])
    h = np.array([[0.1, 0.2, 0.3, 0.1], [-0.1, 0.05, 0.2, -0.1]])
    mask = np.array([[False, True, False, False], [False, False, False, True]])
    grid = FieldGrid(phi * u.rad, lon * u.rad, h * u.m, E, "F", mask=mask)
    lin = HarmonicGridLinearisation(
        _harmonic(BASE), grid, **KW, magnitude=True, block_size=2
    )
    x = np.r_[BASE, phi, lon, h.ravel()]

    def direct(x):
        return _physical(x[:4], x[4:6, None], x[None, 6:10], x[10:].reshape(2, 4))

    assert_allclose(_nominal(BASE, grid), direct(x), rtol=4e-15, atol=2e-15)
    # Independent five-point derivative of analytic Cartesian field for each
    # coefficient and each original grid parameter; no package recurrence.
    eps = 1e-4
    cols = []
    for j in range(len(x)):
        v = np.zeros_like(x)
        v[j] = eps
        cols.append(
            (
                direct(x - 2 * v)
                - 8 * direct(x - v)
                + 8 * direct(x + v)
                - direct(x + 2 * v)
            )
            / (12 * eps)
        )
    dense = np.stack(cols, axis=-1)
    dense[:, mask, :] = 0
    rng = np.random.default_rng(81)
    d = rng.normal(size=len(x))
    w = rng.normal(size=(6, 2, 4))
    response = lin.apply(
        _harmonic(d[:4]),
        latitude=d[4:6] * u.rad,
        longitude=d[6:10] * u.rad,
        height=d[10:].reshape(2, 4) * u.m,
    )
    values = _array(response)
    assert_allclose(values, dense @ d, rtol=4e-10, atol=4e-10)
    adj = lin.transpose(GridFieldResponse(*w))
    pulled = np.r_[
        adj.coefficients.cosine,
        adj.coefficients.sine[2],
        adj.latitude,
        adj.longitude,
        adj.height.ravel(),
    ]
    expected = dense.reshape(-1, len(x)).T @ w.ravel()
    assert_allclose(pulled, expected, rtol=4e-10, atol=4e-10)
    assert_allclose(np.sum(w * values), pulled @ d, rtol=3e-14, atol=2e-14)
    assert_array_equal(values[:, mask], 0)
    # Different block size preserves all values and original axis assembly.
    other = HarmonicGridLinearisation(
        _harmonic(BASE), grid, **KW, magnitude=True, block_size=64
    )
    assert_allclose(
        _array(
            other.apply(
                _harmonic(d[:4]),
                latitude=d[4:6] * u.rad,
                longitude=d[6:10] * u.rad,
                height=d[10:].reshape(2, 4) * u.m,
            )
        ),
        values,
        rtol=5e-14,
        atol=3e-14,
    )
    adj2 = other.transpose(GridFieldResponse(*w))
    assert_allclose(
        np.r_[
            adj2.coefficients.cosine,
            adj2.coefficients.sine[2],
            adj2.latitude,
            adj2.longitude,
            adj2.height.ravel(),
        ],
        pulled,
        rtol=5e-14,
        atol=3e-14,
    )

    # Perturb the actual nonlinear public evaluation, not just control.
    def actual(z):
        g = replace(
            grid,
            latitude=z[4:6] * u.rad,
            longitude=z[6:10] * u.rad,
            height=z[10:].reshape(2, 4) * u.m,
        )
        return _nominal(z[:4], g)

    step = 1e-5
    finite = (actual(x + step * d) - actual(x - step * d)) / (2 * step)
    finite[:, mask] = 0
    assert_allclose(values, finite, rtol=2e-8, atol=3e-9)


def test_seam_accumulates_and_height_broadcast_transpose():
    lon = np.linspace(0, 360, 5)
    grid = FieldGrid([22] * u.deg, lon * u.deg, 0 * u.m, E, "F")
    lin = HarmonicGridLinearisation(_harmonic(BASE), grid, **KW)
    w = np.zeros((5, 1, 5))
    w[0, 0, [0, -1]] = 1.0
    both = lin.transpose(GridFieldResponse(*w))
    w[0, 0, -1] = 0
    first = lin.transpose(GridFieldResponse(*w))
    assert_allclose(
        both.coefficients.cosine, 2 * first.coefficients.cosine, rtol=0, atol=2e-15
    )
    assert_allclose(
        both.coefficients.sine, 2 * first.coefficients.sine, rtol=0, atol=2e-15
    )
    assert_allclose(both.height, 2 * first.height, rtol=4e-15, atol=2e-15)
    assert_allclose(both.latitude, 2 * first.latitude, rtol=4e-15, atol=2e-15)
    assert_allclose(both.longitude[0], first.longitude[0], rtol=4e-15)
    assert_allclose(both.longitude[-1], first.longitude[0], rtol=4e-15)
    assert both.height.shape == ()
    assert first.latitude.shape == (1,)
    d = lin.apply(height=2 * u.m)
    assert_allclose(
        2 * both.height,
        d.potential.magnitude[0, 0] + d.potential.magnitude[0, -1],
        rtol=4e-15,
    )


def test_polar_meridian_and_masked_null():
    grid = FieldGrid([90, -90] * u.deg, [0.4, 0.7] * u.rad, [0, 0.1] * u.m, E, "F")
    lin = HarmonicGridLinearisation(_harmonic(BASE), grid, **KW, magnitude=True)
    d = lin.apply(longitude=[1.0, -0.6] * u.rad)
    step = 1e-5
    phi = np.array([np.pi / 2, -np.pi / 2])[:, None]
    lon = np.array([0.4, 0.7])[None, :]
    h = np.array([0, 0.1])[:, None]
    expected = (
        _physical(BASE, phi, lon + step * np.array([1.0, -0.6]), h)
        - _physical(BASE, phi, lon - step * np.array([1.0, -0.6]), h)
    ) / (2 * step)
    assert_allclose(_array(d), expected, rtol=1e-8, atol=2e-10)
    zero = FieldGrid([0] * u.deg, [0] * u.deg, 0 * u.m, E, "F")
    with pytest.raises(ValueError, match="not differentiable"):
        HarmonicGridLinearisation(
            Harmonics([0], [0]),
            zero,
            gm=GM * u.m**3 / u.s**2,
            reference_radius=R * u.m,
            magnitude=True,
        )
    masked = replace(zero, mask=[[True]])
    lin = HarmonicGridLinearisation(
        Harmonics([0], [0]),
        masked,
        gm=GM * u.m**3 / u.s**2,
        reference_radius=R * u.m,
        magnitude=True,
    )
    assert_array_equal(_array(lin.apply(Harmonics([1], [0]))), 0)
    adj = lin.transpose(GridFieldResponse(*(np.ones((1, 1)) for _ in range(6))))
    assert_array_equal(adj.coefficients.cosine, 0)
    assert_array_equal(adj.height, 0)
    with pytest.raises(ValueError, match="shape"):
        lin.apply(height=[1] * u.m)
    with pytest.raises(ValueError, match="match"):
        lin.transpose(GridFieldResponse(*(np.ones((2, 1)) for _ in range(6))))


def test_irregular_axes_row_height_and_zero_norm_without_magnitude():
    phi = np.array([[0.3, 0.31], [-0.2, -0.23]])
    lon = np.array([[0.1, 0.6], [0.4, -0.3]])
    h = np.array([[0.05], [-0.1]])
    grid = FieldGrid(
        phi * u.rad, lon * u.rad, h * u.m, E, "F", mask=[[False, True], [False, False]]
    )
    lin = HarmonicGridLinearisation(_harmonic(BASE), grid, **KW, block_size=1)
    dphi = np.array([[0.1, -0.2], [0.3, 0.1]])
    dlon = np.array([[0.5, 0.4], [-0.1, 0.2]])
    dh = np.array([[0.2], [-0.3]])
    result = lin.apply(latitude=dphi * u.rad, longitude=dlon * u.rad, height=dh * u.m)
    assert result.magnitude is None
    step = 1e-5
    expected = (
        _physical(BASE, phi + step * dphi, lon + step * dlon, h + step * dh)
        - _physical(BASE, phi - step * dphi, lon - step * dlon, h - step * dh)
    ) / (2 * step)
    expected[:, grid.mask] = 0
    assert_allclose(_array(result), expected[:5], rtol=2e-8, atol=2e-9)
    rng = np.random.default_rng(972)
    w = rng.normal(size=(5, 2, 2))
    adj = lin.transpose(GridFieldResponse(*w))
    assert adj.latitude.shape == phi.shape
    assert adj.longitude.shape == lon.shape
    assert adj.height.shape == h.shape
    assert_allclose(
        np.sum(w * _array(result)),
        np.sum(adj.latitude * dphi)
        + np.sum(adj.longitude * dlon)
        + np.sum(adj.height * dh),
        rtol=4e-14,
        atol=3e-14,
    )
    zero = HarmonicGridLinearisation(
        Harmonics([0], [0]), grid, gm=GM * u.m**3 / u.s**2, reference_radius=R * u.m
    )
    assert_array_equal(_array(zero.apply(height=dh * u.m)), 0)
    with pytest.raises(ValueError, match="five"):
        lin.transpose(GridFieldResponse(None, *w[1:]))


@pytest.mark.parametrize("count", [1, 2])
def test_nonfinite_response_and_shared_height_pullback(count):
    grid = FieldGrid(
        [0] * u.deg,
        np.arange(count) * u.deg,
        0 * u.m,
        Ellipsoid("sphere", "Earth", 1 * u.m, 0),
        "F",
    )
    lin = HarmonicGridLinearisation(
        Harmonics([4], [0]), grid, gm=1 * u.m**3 / u.s**2, reference_radius=1 * u.m
    )
    # dV/dh = -4. Overflow a single contraction, then only the sum of
    # two representable height contributions from the shared parameter.
    w = np.zeros((5, 1, count))
    w[0] = 1e308 / count**2
    with pytest.raises(FloatingPointError):
        lin.transpose(GridFieldResponse(*w))
    with pytest.raises(FloatingPointError):
        lin.apply(height=1e308 * u.m)
