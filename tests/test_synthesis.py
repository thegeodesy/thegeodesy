import numpy as np
import pytest

from thegeodesy.numerics import Harmonics, harmonic_size, synthesis


@pytest.mark.parametrize("size", [1, 3, 64])
def test_repeated_directions(size):
    phi, lam = np.deg2rad([[0, 28, -49, 28, 90, -90], [9, 27, 58, 27, 45, 86]])
    q = np.array([0.9, 1, 1.001, 0.92, 1, 1])
    field = Harmonics([1, 0, 0, 0, 0, 2 / np.sqrt(15)], [0, 0, 1 / np.sqrt(3), 0, 0, 0])
    weights = q[:, None] ** np.arange(3)
    result = synthesis(
        field, phi, lam, degree_weights=weights, block_size=size, gradient=True
    )
    c, s = np.cos(phi), np.sin(phi)
    # At fixed q, 1+qy+q²(x²-y²) on the unit sphere.
    expected = [
        1 + q * c * np.sin(lam) + q**2 * c**2 * np.cos(2 * lam),
        -q * s * np.sin(lam) - q**2 * np.sin(2 * phi) * np.cos(2 * lam),
        q * np.cos(lam) - 2 * q**2 * c * np.sin(2 * lam),
    ]
    np.testing.assert_allclose(result, expected, rtol=0, atol=1.5e-15)
    np.testing.assert_array_equal(
        result.value,
        synthesis(field, phi, lam, degree_weights=weights, block_size=size),
    )


def test_scalar_and_ordered_blocks():
    rng = np.random.default_rng(122)
    c, s = rng.normal(size=(2, harmonic_size(72)))
    n = np.arange(73)
    s[n * (n + 1) // 2] = 0
    field = Harmonics(c, s)
    lon = rng.uniform(-np.pi, np.pi, (5, 20))
    weights = np.exp(-0.04 * n)
    result = synthesis(field, 0.37, lon, degree_weights=weights, block_size=19)
    assert result.shape == lon.shape
    for i in (0, 19, 32, 99):
        scalar = synthesis(field, 0.37, lon.flat[i], degree_weights=weights)
        assert scalar.shape == ()
        assert result.flat[i] == pytest.approx(scalar.item(), abs=1e-13, rel=0)


def test_invalid_sites():
    model = Harmonics([0], [0])
    for phi, lam in [(2, 0), ([0, 1], [[0], [1]]), (0, []), (0, np.nan)]:
        with pytest.raises(ValueError):
            synthesis(model, phi, lam)
    for kw in [
        {"block_size": 0},
        {"degree_weights": [1, 2]},
        {"degree_weights": [np.nan]},
    ]:
        with pytest.raises(ValueError):
            synthesis(model, 0, 0, **kw)
    with pytest.raises(TypeError):
        synthesis(model, 0, 0, gradient="yes")


def test_rotated_zonal_field_and_directional_derivatives():
    from scipy.special import eval_legendre, gammaln, lpmv

    # Addition theorem with pole on the positive x axis, expressed in
    # the geographic basis using independent Ferrers functions.
    n = 32
    m = np.arange(n + 1)
    factor = np.sqrt(
        (1 + (m > 0)) * np.exp(gammaln(n - m + 1) - gammaln(n + m + 1)) / (2 * n + 1)
    )
    c = np.zeros(harmonic_size(n))
    c[-n - 1 :] = (-1.0) ** m * factor * lpmv(m, n, 0.0)
    model = Harmonics(c, np.zeros_like(c))
    phi = np.array([[-1.2, 0.35], [-0.57, 0.93]])
    lam = np.array([[0.3, -0.82], [0.55, 1.73]])
    x = np.cos(phi) * np.cos(lam)
    value = eval_legendre(n, x)
    slope = n * (eval_legendre(n - 1, x) - x * value) / (1 - x**2)

    actual = synthesis(model, phi, lam, gradient=True, block_size=3)

    # Include the round-off of the factorial ratios in the input.
    expected = [value, -slope * np.sin(phi) * np.cos(lam), -slope * np.sin(lam)]
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=0)


def test_strided_site_weights():
    weights = np.arange(48.0).reshape(4, 4, 3).transpose(1, 0, 2)
    latitude = np.linspace(-1.0, 1.0, 16).reshape(4, 4).T
    field = Harmonics([1, 1 / np.sqrt(3), 0, 0, 0, 0], np.zeros(6))
    result = synthesis(field, latitude, 0.0, degree_weights=weights, block_size=3)
    expected = weights[..., 0] + weights[..., 1] * np.sin(latitude)
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=1e-14)
