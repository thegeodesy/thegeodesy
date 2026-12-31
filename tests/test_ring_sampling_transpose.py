"""Independent matrices for Fourier and weighted ring sampling transposes."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.numerics import (
    Harmonics,
    analysis,
    grid_adjoint,
    grid_synthesis,
    longitude_adjoint,
    longitude_synthesis,
)


@pytest.mark.parametrize("count,size", [(3, 4), (5, 3), (8, 8), (1_000_000, 3)])
def test_fourier_transpose(count, size, monkeypatch):
    if count == 1_000_000:

        def forbidden(*args, **kwargs):
            pytest.fail("Oversampled crop must not allocate full FFT")

        monkeypatch.setattr("thegeodesy.numerics._longitude.rfft", forbidden)
        monkeypatch.setattr("thegeodesy.numerics._longitude.irfft", forbidden)
    lon = 0.43 + 2 * np.pi * np.arange(size) / count
    origin = -0.17
    phase = (lon[:, None] - origin) * np.arange(1, 4)
    A = np.column_stack((np.ones(size), 2 * np.cos(phase), -2 * np.sin(phase)))
    coeff = np.array([0.3, -0.2, 0.1, 0.7, -0.4, 0.6, 0.2])
    F = np.r_[coeff[0], coeff[1:4] + 1j * coeff[4:]]
    got = longitude_synthesis(F, lon, origin=origin, sample_count=count)
    assert_allclose(got, A @ coeff, rtol=0, atol=3e-14)
    for y in np.vstack((np.eye(size), np.arange(size) / 5 - 0.2)):
        adj = longitude_adjoint(y, 3, lon, origin=origin, sample_count=count)
        vector = np.r_[adj[0].real, adj[1:].real, adj[1:].imag]
        assert_allclose(vector, A.T @ y, rtol=0, atol=3e-14)
        assert_allclose(y @ got, np.real(np.vdot(adj, F)), rtol=0, atol=3e-14)


@pytest.mark.parametrize("count,size", [(3, 4), (1_000_000, 3)])
def test_weighted_grid_transpose_and_quadrature_still_strict(count, size):
    phi = np.array([0.2, -0.4, 0.2])
    lon = 0.3 + 2 * np.pi * np.arange(size) / count
    w = np.array([[1, 2, 3], [2, -1, 4], [-1, 0, 2.0]])
    c = np.array([1.0, 2, 3, 4, 5, 6])
    s = np.array([0.0, 0, -2, 0, -3, 1])
    y = np.arange(3 * size).reshape(3, size) / (3 * size) - 0.3
    # Independent degree-two polynomials and trig, packed design.
    t = np.sin(phi)[:, None]
    q = np.cos(phi)[:, None]
    p = np.column_stack(
        (
            np.ones(3),
            np.sqrt(3) * t,
            np.sqrt(3) * q,
            np.sqrt(5) / 2 * (3 * t * t - 1),
            np.sqrt(15) * t * q,
            np.sqrt(15) / 2 * q * q,
        )
    )
    p *= w[:, [0, 1, 1, 2, 2, 2]]
    angles = lon[:, None] * np.array([0, 0, 1, 0, 1, 2])
    Ac = p[:, None, :] * np.cos(angles)
    As = p[:, None, :] * np.sin(angles)
    for block in (1, 64):
        adj = grid_adjoint(
            y, 2, phi, lon, sample_count=count, degree_weights=w, block_size=block
        )
        assert_allclose(adj.cosine, np.einsum("ij,ijk->k", y, Ac), rtol=0, atol=3e-14)
        assert_allclose(adj.sine, np.einsum("ij,ijk->k", y, As), rtol=0, atol=3e-14)
        got = grid_synthesis(
            Harmonics(c, s),
            phi,
            lon,
            sample_count=count,
            degree_weights=w,
            block_size=block,
        )
        assert_allclose(
            np.sum(y * got), adj.cosine @ c + adj.sine @ s, rtol=0, atol=5e-14
        )
    with pytest.raises(ValueError, match=r"Insufficient|eastward"):
        analysis(y, 2, phi, lon)
    with pytest.raises(ValueError, match=r"Insufficient|eastward"):
        grid_adjoint(y, 2, phi, lon)
    with pytest.raises(ValueError):
        grid_adjoint(y, 2, phi, lon, sample_count=count, degree_weights=[1, 2])


@pytest.mark.parametrize("count,size", [(1, 2), (2, 2), (1_000_000, 3)])
def test_weighted_projection_extreme_scales(count, size):
    # At the equator P11 = sqrt(3). Form the finite sample-weight
    # product before summing. The separate projection would overflow
    # or lose precision for the two scales.
    lon = 0.22 + 2 * np.pi * np.arange(size) / count
    for y, w in ((1e308, 1e-308), (1e-320, 1e308)):
        adj = grid_adjoint(
            np.full((1, size), y),
            1,
            [0],
            lon,
            sample_count=count,
            degree_weights=[w, w],
        )
        scale = y * w
        expected = np.array([size, 0, np.sqrt(3) * np.cos(lon).sum()])
        expected_s = np.array([0, 0, np.sqrt(3) * np.sin(lon).sum()])
        # Allow roundoff of a few terms including the repeated 2 pi seam.
        assert_allclose(adj.cosine, scale * expected, rtol=0, atol=5e-15 * scale)
        assert_allclose(adj.sine, scale * expected_s, rtol=0, atol=5e-15 * scale)


def test_ring_scales_are_independent():
    # Isolate one degree per ring. A scale appropriate for the first
    # ring must preserve the subnormal samples of the second.
    samples = np.array([[1e308, 1e308], [1e-320, 1e-320], [2.0, 2.0]])
    lat = [0, np.pi / 2, 0]
    lon = [0, 2 * np.pi]
    weights = [[1e-308, 0, 0], [0, 1e308, 0], [0, 0, 1.5]]
    together = grid_adjoint(
        samples, 2, lat, lon, degree_weights=weights, sample_count=1
    )
    separate = grid_adjoint(
        samples, 2, lat, lon, degree_weights=weights, sample_count=1, block_size=1
    )
    assert_allclose(together.cosine, separate.cosine, rtol=0, atol=0)
    assert_allclose(
        together.cosine[1], 2 * (1e-320 * 1e308) * np.sqrt(3), rtol=2e-15, atol=0
    )
