import numpy as np
import pytest
from scipy.special import eval_legendre, gammaln, lpmv

from thegeodesy.numerics import associated_legendre, harmonic_index, legendre


def test_polynomials():
    x = np.array([[-1.0, -0.43], [0.0, 1.0]])
    p = legendre(2190, x)
    for n in (0, 1, 2, 80, 2190):
        expected = eval_legendre(n, x)
        expected[0, 0] = (-1.0) ** n
        np.testing.assert_allclose(p[n], expected, atol=5e-15, rtol=0)


def test_independent_ferrers():
    phi = np.array([[-0.67, 0.32], [0.251, -0.4]])
    p, north, east = associated_legendre(15, phi)
    n, m = np.tril_indices(16)
    x, c = np.sin(phi)[..., None], np.cos(phi)[..., None]
    scale = (-1.0) ** m * np.sqrt(
        (1 + (m > 0)) * (2 * n + 1) * np.exp(gammaln(n - m + 1) - gammaln(n + m + 1))
    )
    expected = scale * lpmv(m, n, x)
    lower = scale * lpmv(m, np.maximum(0, n - 1), x)
    for actual, target in [
        (p, expected),
        (north, ((n + m) * lower - n * x * expected) / c),
        (east, m * expected / c),
    ]:
        np.testing.assert_allclose(actual, target, atol=3e-13, rtol=1e-14)


@pytest.mark.parametrize("sign", [-1, 1])
def test_axis_limit(sign):
    p, north, east = associated_legendre(30, sign * np.pi / 2)
    for n in range(1, 31):
        start = harmonic_index(n, 0)
        limit = np.sqrt(n * (n + 1) * (2 * n + 1) / 2)
        assert p[start] == pytest.approx(sign**n * np.sqrt(2 * n + 1), rel=5e-14)
        assert north[start + 1] == pytest.approx(-(sign**n) * limit, rel=5e-14)
        assert east[start + 1] == pytest.approx(sign ** (n - 1) * limit, rel=5e-14)
        assert not np.any(p[start + 1 : start + n + 1])
        assert not np.any(north[start + 2 : start + n + 1])
        assert not np.any(east[start + 2 : start + n + 1])


def test_high_order_recovery():
    # Near m = n/e, the sectoral seed underflows in unscaled binary64.
    # Test the addition theorem and both of its differentiated forms.
    n = 2190
    start = harmonic_index(n, 0)
    p, north, east = associated_legendre(n, np.arccos(1 / np.e))
    assert abs(p[start + 805]) > 0.1
    for values, power in [(p, 1), (north, n * (n + 1) / 2), (east, n * (n + 1) / 2)]:
        row = values[start:]
        assert row @ row == pytest.approx((2 * n + 1) * power, rel=3e-12)


def test_validation():
    for x in [np.nan, 2, [], [np.inf]]:
        with pytest.raises(ValueError):
            associated_legendre(1, x)
    with pytest.raises(ValueError):
        legendre(3, -1.001)
    with pytest.raises(TypeError):
        associated_legendre(False, 1.0)


def test_high_degree_endpoints_and_band_limit():
    from thegeodesy.numerics._legendre import _rows

    with pytest.raises(ValueError, match="2190"):
        associated_legendre(4320, 0.0)
    for n, p, d, e in _rows(2190, np.deg2rad([-90, 89.99999999, 90]), gradient=True):
        if n == 2190:
            for values, power in [(p, 1), (d, n * (n + 1) / 2), (e, n * (n + 1) / 2)]:
                np.testing.assert_allclose(
                    np.sum(values**2, axis=1), (2 * n + 1) * power, rtol=3e-15
                )
