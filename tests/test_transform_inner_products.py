"""Independent degree-two real basis matrices for transform inner products."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import roots_legendre

from thegeodesy.numerics import (
    Harmonics,
    analysis,
    analysis_adjoint,
    grid_adjoint,
    grid_synthesis,
    synthesis,
    synthesis_adjoint,
)

# Closed-form polynomials through degree 2; 4pi norm, no CS phase.
# Small matrix dimensions and order-one terms: 128 eps for dot-product
# accumulation, trigonometric evaluation and the low-order FFT.
TOL = 128 * np.finfo(float).eps


def matrix(phi, lam):
    x = np.sin(phi)
    c = np.cos(phi)
    p = np.stack(
        [
            np.ones_like(x),
            np.sqrt(3) * x,
            np.sqrt(3) * c,
            np.sqrt(5) * (3 * x**2 - 1) / 2,
            np.sqrt(15) * x * c,
            np.sqrt(15) * c**2 / 2,
        ],
        axis=-1,
    )
    order = np.array([0, 0, 1, 0, 1, 2])
    return np.concatenate(
        [p * np.cos(lam[..., None] * order), p * np.sin(lam[..., None] * order)],
        axis=-1,
    ).reshape(-1, 12)


def vector(f):
    return np.r_[f.cosine, f.sine]


def check(got, expected):
    defect = np.max(np.abs(got - expected))
    print(f"max absolute error = {defect:.17g}")
    assert_allclose(got, expected, rtol=0, atol=TOL)


FIELD = Harmonics([0.1, -0.3, 0.2, 0.6, -0.4, 0.1], [0, 0, 0.7, 0, -0.1, 0.2])


@pytest.mark.parametrize("blocks", [1, 3])
def test_paired_dense(blocks):
    phi = np.array([[0.4, -0.8, 0.4], [np.pi / 2, -0.3, 0.0]])
    lam = np.array([[0.23, -0.7, 0.23], [0.9, 2.1, -0.2]])
    a = matrix(phi, lam)
    y = np.arange(6).reshape(2, 3) / 7 - 0.4
    f = vector(FIELD)
    got = synthesis(FIELD, phi, lam, block_size=blocks)
    dual = vector(synthesis_adjoint(y, 2, phi, lam, block_size=blocks))
    check(got.ravel(), a @ f)
    check(dual, a.T @ y.ravel())
    check(np.vdot(got, y), f @ dual)


@pytest.mark.parametrize("seam", [False, True])
def test_grid_dense(seam):
    phi = np.array([0.32, -0.8, 0.32])
    lam = 0.37 + np.arange(6 + int(seam)) * (2 * np.pi / 6)
    a = matrix(*np.meshgrid(phi, lam, indexing="ij"))
    y = np.arange(len(phi) * len(lam)).reshape(len(phi), -1) / 23 - 0.2
    f = vector(FIELD)
    got = grid_synthesis(FIELD, phi, lam, block_size=2)
    dual = vector(grid_adjoint(y, 2, phi, lam, block_size=2))
    check(got.ravel(), a @ f)
    check(dual, a.T @ y.ravel())
    check(np.vdot(got, y), f @ dual)


def test_weighted_analysis_dense():
    # Independent Gauss rule: reverse latitude order and oversample longitude.
    nodes, rings = roots_legendre(4)
    phi = np.arcsin(nodes[::-1])
    lam = -0.29 + np.arange(7) * (2 * np.pi / 7)
    a = matrix(*np.meshgrid(phi, lam, indexing="ij"))
    w = np.repeat(rings[::-1] / (2 * len(lam)), len(lam))
    projector = a.T * w
    y = np.arange(28).reshape(4, 7) / 31 - 0.7
    f = vector(FIELD)
    got = vector(analysis(y, 2, phi, lam, block_size=2))
    dual = analysis_adjoint(FIELD, phi, lam, block_size=2)
    check(got, projector @ y.ravel())
    check(dual.ravel(), projector.T @ f)
    check(f @ got, np.vdot(dual, y))


def test_reject_masked_and_mismatched_samples():
    phi = np.array([0.2, -0.3])
    lam = np.arange(5) * (2 * np.pi / 5)
    with pytest.raises(TypeError):
        grid_adjoint(np.ma.masked_all((2, 5)), 2, phi, lam)
    with pytest.raises(TypeError):
        synthesis_adjoint(np.ma.masked_all(2), 2, phi, [1, 2])
    with pytest.raises(ValueError):
        grid_adjoint(np.zeros((5, 2)), 2, phi, lam)
    nodes, _ = roots_legendre(3)
    with pytest.raises(TypeError):
        analysis(np.ma.masked_all((3, 5)), 2, np.arcsin(nodes), lam)
