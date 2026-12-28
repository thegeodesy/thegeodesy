import numpy as np
import pytest

from thegeodesy.numerics import (
    AngularField,
    Harmonics,
    analysis,
    analysis_adjoint,
    gauss_legendre_grid,
    grid_adjoint,
    grid_synthesis,
    harmonic_size,
    synthesis,
    synthesis_adjoint,
)


def random_field(rng, n):
    c, s = rng.normal(size=(2, harmonic_size(n))) / (n + 1)
    k = np.arange(n + 1)
    s[k * (k + 1) // 2] = 0.0
    return Harmonics(c, s)


def dot(field, other):
    return field.cosine @ other.cosine + field.sine @ other.sine


@pytest.mark.parametrize("n", [0, 1, 8, 64])
def test_quadrature(n):
    rng = np.random.default_rng(25)
    field = random_field(rng, n)
    lat, lon, w = gauss_legendre_grid(n, origin=-0.38)
    actual = grid_synthesis(field, lat, lon, block_size=5)
    other = rng.normal(size=actual.shape)
    assert w.sum() == pytest.approx(1.0, rel=1e-15)
    # Area-weighted spatial power is the unweighted coefficient norm.
    assert w @ np.mean(actual**2, axis=1) == pytest.approx(
        dot(field, field), abs=3e-13, rel=0
    )
    recovered = analysis(actual[::-1], n, lat[::-1], lon)
    for key in ("cosine", "sine"):
        np.testing.assert_allclose(
            getattr(recovered, key), getattr(field, key), atol=2e-13, rtol=0
        )
    left = dot(field, analysis(other, n, lat, lon))
    right = np.sum(analysis_adjoint(field, lat, lon) * other)
    assert left == pytest.approx(right, abs=1e-13, rel=0)


@pytest.mark.parametrize("repeat", [True, False])
def test_grid_transpose(repeat):
    rng = np.random.default_rng(1)
    field = random_field(rng, 6)
    lat = np.array([0.61, -np.pi / 2, 0.73, 0.61])
    lon = 0.19 + np.arange(16 + int(repeat)) * np.pi / 8
    samples = rng.normal(size=(4, len(lon)))
    original = samples.copy()
    actual = grid_synthesis(field, lat, lon)
    reference = synthesis(field, *np.meshgrid(lat, lon, indexing="ij"))
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-14)
    dual = grid_adjoint(samples, 6, lat, lon, block_size=3)
    assert np.sum(actual * samples) == pytest.approx(dot(field, dual), abs=5e-14, rel=0)
    np.testing.assert_array_equal(samples, original)


@pytest.mark.parametrize("gradient", [False, True])
@pytest.mark.parametrize("per_site", [False, True])
def test_site_transpose(gradient, per_site):
    rng = np.random.default_rng(71)
    field = random_field(rng, 15)
    lat = np.array([0.8, 0.2, 0.8, -np.pi / 2, np.pi / 2])
    lon = np.array([0.3, 0.4, 0.3, 0.9, -0.6])
    w = rng.normal(size=(5, 16) if per_site else 16)
    y = AngularField(*rng.normal(size=(3, 5))) if gradient else rng.normal(size=5)
    actual = synthesis(field, lat, lon, gradient=gradient, degree_weights=w)
    dual = synthesis_adjoint(y, 15, lat, lon, degree_weights=w, block_size=2)
    # Scale the defect by both spatial norms to allow cancellation.
    scale = np.linalg.norm(actual) * np.linalg.norm(y)
    assert abs(np.vdot(actual, y) - dot(field, dual)) < 1e-14 * scale


def test_invalid_quadrature():
    lat, lon, _ = gauss_legendre_grid(3)
    for rows, cols in [
        (lat[:-1], lon),
        (lat, lon[:-1]),
        (lat, np.r_[lon, 2 * np.pi]),
        (lat + 0.1, lon),
    ]:
        with pytest.raises(ValueError):
            analysis(np.ones((len(rows), len(cols))), 3, rows, cols)
    with pytest.raises(ValueError):
        analysis(np.ones((1, 7)), 3, lat, lon)
    with pytest.raises(ValueError):
        analysis(np.full((4, 7), np.nan), 3, lat, lon)
    with pytest.raises(TypeError):
        analysis(np.ma.masked_all((4, 7)), 3, lat, lon)


def test_oversampled_analysis_and_even_longitude_count():
    # Constant plus an east-facing dipole. A band-limited projection
    # at degree 1 integrates both amplitudes even on a finer mesh.
    phi = gauss_legendre_grid(6).latitude
    lon = 0.2 + np.arange(16) * np.pi / 8
    data = -2 + np.cos(phi[:, None]) * np.sin(lon)
    series = analysis(data, 1, phi, lon, block_size=2)
    np.testing.assert_allclose(series.cosine, [-2, 0, 0], atol=3e-15, rtol=0)
    np.testing.assert_allclose(series.sine, [0, 0, 1 / np.sqrt(3)], atol=3e-15, rtol=0)


@pytest.mark.parametrize("operation", [grid_synthesis, analysis_adjoint])
def test_require_real_field(operation):
    with pytest.raises(TypeError):
        operation(None, [0], [0])
