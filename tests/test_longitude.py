import numpy as np
import pytest
from scipy.special import eval_legendre

from thegeodesy.numerics import longitude_count, longitude_synthesis, zonal_orders


@pytest.mark.parametrize("count,extra", [(7, 0), (8, 1), (7, 1)])
def test_phase(count, extra):
    lon = 0.35 + np.arange(count + extra) * 2 * np.pi / count
    assert longitude_count(lon) == count
    result = longitude_synthesis([4, 0.5j, 0, 1 - 2j], lon, origin=-0.6)
    x = lon + 0.6
    expected = 4 - np.sin(x) + 2 * np.cos(3 * x) + 4 * np.sin(3 * x)
    np.testing.assert_allclose(result, expected, atol=2e-14, rtol=0)
    if extra:
        assert result[0] == result[-1]


@pytest.mark.parametrize("degree", [0, 2, 17, 1120])
def test_direct_zonal_sum(degree):
    lon = -0.3 + np.arange(2 * degree + 1) * 2 * np.pi / (2 * degree + 1)
    lat = np.array([-np.pi / 2, -0.14, 0.5, np.pi / 2])
    n = np.arange(degree + 1)
    c = np.cos(n) / (1.0 + n)
    orders = zonal_orders(lat, 0.64, c)
    assert not orders[[0, -1], 1:].any()
    actual = longitude_synthesis(orders, lon, origin=2.0)
    delta = lon[:: max(1, degree // 3)] - 2.0
    x = np.sin(lat[:, None]) * np.sin(0.64) + np.cos(lat[:, None]) * np.cos(
        0.64
    ) * np.cos(delta)
    expected = np.einsum("n,nij->ij", c, eval_legendre(n[:, None, None], x))
    # Allow round-off in two independent polynomial recurrences.
    np.testing.assert_allclose(
        actual[:, :: max(1, degree // 3)], expected, atol=2e-12, rtol=0
    )


def test_invalid_grids_and_orders():
    for lon in [[0, np.pi, 4], [1, 0], [0, 1, 2], [], [[0]], [np.nan]]:
        with pytest.raises(ValueError):
            longitude_count(lon)
    for terms in [[1j], [2, np.inf], [], [0, 1]]:
        with pytest.raises(ValueError):
            longitude_synthesis(terms, [0, np.pi, 2 * np.pi])
    with pytest.raises(ValueError):
        zonal_orders([0], 0, [])
    with pytest.raises(ValueError):
        zonal_orders([0], [0], [1])


@pytest.mark.parametrize(
    "first,count,extra", [(0, 2880, 0), (1, 2160, 0), (0, 5760, 1), (0, 10800, 1)]
)
def test_global_mesh_precision(first, count, extra):
    lon = np.deg2rad(np.arange(first, first + count + extra) / (count // 360))
    assert longitude_count(lon) == count


def test_coincident_and_antipodal():
    n = 1120
    orders = zonal_orders([0.64, -0.64], 0.64, np.ones(n + 1))
    lon = np.arange(2 * n + 2) * np.pi / (n + 1)
    actual = longitude_synthesis(orders, lon)
    # P_k(+/-1)=(+/-1)^k. An ulp in cos(distance) is amplified
    # by sum(k(k+1)/2) at the peak of the kernel.
    tol = 4 * np.finfo(float).eps * n * (n + 1) * (n + 2) / 6
    np.testing.assert_allclose(
        [actual[0, 0], actual[1, n + 1]], [n + 1, 1], rtol=0, atol=tol
    )


def test_fourier_overflow():
    with pytest.raises(FloatingPointError):
        longitude_synthesis([1e308, 1e308], np.arange(3) * 2 * np.pi / 3)
