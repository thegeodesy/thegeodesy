"""Independent shifted Fourier sums and complete-ring rejection controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.numerics import (
    Harmonics,
    grid_adjoint,
    grid_synthesis,
    longitude_count,
    longitude_synthesis,
)

ATOL = 64 * np.finfo(float).eps


@pytest.mark.parametrize("count", [7, 8])
@pytest.mark.parametrize("seam", [False, True])
@pytest.mark.parametrize("mode", ["cosine", "sine"])
def test_pure_modes_on_shifted_ring(count, seam, mode):
    origin = -0.19
    lon = 0.43 + np.arange(count + int(seam)) * 2 * np.pi / count
    orders = np.zeros(4, dtype=complex)
    orders[3] = 0.5 if mode == "cosine" else -0.5j
    ref = (np.cos if mode == "cosine" else np.sin)(3 * (lon - origin))
    actual = longitude_synthesis(orders, lon, origin=origin)
    print("max abs ring error", np.max(np.abs(actual - ref)))
    assert_allclose(actual, ref, rtol=0, atol=ATOL)
    assert longitude_count(lon) == count
    if seam:
        assert actual[-1] == actual[0]


def test_order_zero_and_invalid_rings():
    np.testing.assert_array_equal(longitude_synthesis([2.5], [0.37]), [2.5])
    for count in [5, 6]:
        lon = 0.3 + np.arange(count) * 2 * np.pi / count
        for value in [0.5, -0.5j]:
            with pytest.raises(ValueError, match="Too few"):
                longitude_synthesis([0, 0, 0, value], lon)
    lon = 0.3 + np.arange(7) * 2 * np.pi / 7
    with pytest.raises(ValueError, match="eastward"):
        longitude_count(lon[::-1])
    with pytest.raises(ValueError):
        longitude_synthesis([0, 1], lon[::-1])
    with pytest.raises(ValueError):
        longitude_synthesis([1j], lon)
    with pytest.raises(ValueError):
        longitude_count([])


@pytest.mark.parametrize("count", [7, 8])
def test_sectoral_grid_seam_transpose(count):
    # Fully normalised P33=sqrt(35/8)*cos(phi)^3, direct trig.
    phi = np.array([0.2, -0.4, 0.2])
    lon = 0.31 + np.arange(count + 1) * 2 * np.pi / count
    c, s = np.zeros((2, 10))
    c[-1], s[-1] = 0.4, -0.6
    p = np.sqrt(35 / 8) * np.cos(phi) ** 3
    cf = p[:, None] * np.cos(3 * lon)
    sf = p[:, None] * np.sin(3 * lon)
    expected = 0.4 * cf - 0.6 * sf
    got = grid_synthesis(Harmonics(c, s), phi, lon)
    print("max abs grid error", np.max(np.abs(got - expected)))
    assert_allclose(got, expected, rtol=0, atol=ATOL)
    y = np.arange(got.size).reshape(got.shape) / got.size - 0.5
    dual = grid_adjoint(y, 3, phi, lon)
    assert_allclose(
        [dual.cosine[-1], dual.sine[-1]],
        [(cf * y).sum(), (sf * y).sum()],
        rtol=0,
        atol=ATOL,
    )
