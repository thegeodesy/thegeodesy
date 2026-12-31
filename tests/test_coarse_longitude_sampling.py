"""Resolved FFT decimation is sampling, not coarse-grid inversion."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy.numerics import (
    Harmonics,
    analysis,
    grid_adjoint,
    grid_synthesis,
    longitude_synthesis,
)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 9, 12])
def test_coarse_shifted_modes_and_crop(count):
    # Includes coarse Nyquist sine/cosine for even counts, and orders
    # beyond coarse Nyquist. Independent direct complex exponential sum.
    origin = -0.43
    lon = 0.27 + 2 * np.pi * np.arange(count + 1) / count
    orders = np.array([0.2, -0.3j, 0.5 + 0.2j, -0.7 + 0.4j, 0.3 - 0.9j])
    direct = orders[0].real + 2 * np.real(
        np.exp(1j * (lon[:, None] - origin) * np.arange(1, 5)) @ orders[1:]
    )
    # Unit-scale terms, fewer than 10 orders; allow phase and FFT rounding.
    got = longitude_synthesis(orders, lon, origin=origin, sample_count=count)
    assert_allclose(got, direct, rtol=0, atol=4e-14)
    assert got[-1] == got[0]
    crop = lon[1 : max(2, count)]
    assert_allclose(
        longitude_synthesis(orders, crop, origin=origin, sample_count=count),
        direct[1 : max(2, count)],
        rtol=0,
        atol=4e-14,
    )
    q = (9 + count - 1) // count
    dense = lon[0] + 2 * np.pi * np.arange(q * count) / (q * count)
    assert_allclose(
        got[:-1],
        longitude_synthesis(orders, dense, origin=origin)[::q],
        rtol=0,
        atol=4e-14,
    )


def test_weighted_ring_sampling_and_inverse_rejection():
    # Sectoral P22=sqrt(15)/2 cos²(phi), with order 2 beyond N=3 Nyquist.
    phi = np.array([0.2, -0.4, np.pi / 2])
    lon = 0.38 + 2 * np.pi * np.arange(4) / 3
    c, s = np.zeros((2, 6))
    c[0], c[-1], s[-1] = 1.0, 0.6, -0.7
    w = np.array([[1.0, 2.0, 3.0], [2.0, 0.0, -1.0], [4.0, 0.0, 1.0]])
    expected = w[:, :1] + w[:, 2:] * (np.sqrt(15) / 2 * np.cos(phi) ** 2)[:, None] * (
        0.6 * np.cos(2 * lon) - 0.7 * np.sin(2 * lon)
    )
    for block in (1, 64):
        got = grid_synthesis(
            Harmonics(c, s),
            phi,
            lon,
            degree_weights=w,
            sample_count=3,
            block_size=block,
        )
        assert_allclose(got, expected, rtol=0, atol=4e-14)
        assert_array_equal(got[:, 0], got[:, -1])
    with pytest.raises(ValueError, match="Insufficient"):
        grid_synthesis(Harmonics(c, s), phi, lon)
    with pytest.raises(ValueError, match="Insufficient"):
        grid_adjoint(got, 2, phi, lon)
    with pytest.raises(ValueError, match="Insufficient"):
        analysis(got, 2, phi, lon)


def test_invalid_sampling_counts_and_crops():
    for count in (0, -1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            longitude_synthesis([1], [0], sample_count=count)
    for lon in ([0, 0.1], [], [0, -np.pi], [0, np.pi, 2 * np.pi, 3 * np.pi]):
        with pytest.raises(ValueError):
            longitude_synthesis([1], lon, sample_count=2)


def test_short_crop_on_fine_grid(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A short crop should not allocate the complete fine circle")

    monkeypatch.setattr("thegeodesy.numerics._longitude.irfft", forbidden)
    count = 1_000_000
    lon = 0.3 + 2 * np.pi * np.arange(3) / count
    orders = np.array([[1, -0.5j], [0, 0.5]])
    result = longitude_synthesis(orders, lon, origin=-0.1, sample_count=count)
    expected = np.stack((1 + np.sin(lon + 0.1), np.cos(lon + 0.1)))
    assert_allclose(result, expected, atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        longitude_synthesis(orders, [0, 0], sample_count=10**14)


def test_decimated_samples_release_dense_workspace():
    orders = np.ones(41)
    result = longitude_synthesis(orders, [0, np.pi], sample_count=2)
    assert result.flags.owndata
    assert_allclose(result, [81, 1], rtol=0, atol=3e-14)
