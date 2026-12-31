"""Synthetic levels in metres against elapsed days of 86400 seconds."""

import tracemalloc

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis.constituents import fit_constituents

# Allow accumulated double rounding over thousands of small QR updates.
TOL = 2e-11


def levels():
    hours = np.arange(8830)
    days = (hours + hours // 73) / 24
    phase = 2 * np.pi * days[:, None] * [1, 1.93, 5]
    x = np.column_stack((np.ones(len(days)), days / 365))
    real = np.array([1.0, 0.3, -0.7])
    imag = np.array([-0.4, 0.2, 0.1])
    y = 3 - days / 365 + np.cos(phase) @ real - np.sin(phase) @ imag
    return y, np.exp(1j * phase), x, real + 1j * imag


@pytest.mark.parametrize("size", [3, 127, 8192, 10000])
def test_gapped_levels(size):
    y, z, x, known = levels()
    weights = np.linspace(0.5, 2, len(y))
    weights[::13] = 0
    fit = fit_constituents(
        y, z, nuisance=x, weights=weights, block_size=size, rtol=0.001
    )
    assert_allclose(fit.coefficients, known, atol=TOL, rtol=0)
    assert_allclose(fit.nuisance, [3, -1], atol=TOL, rtol=0)

    # Include residual noise to distinguish weighting from unweighted fitting.
    y += np.random.default_rng(84).normal(0, 0.1, len(y))
    design = np.column_stack((x, z.real, -z.imag)) * np.sqrt(weights[:, None])
    expected = np.linalg.lstsq(design, y * np.sqrt(weights), rcond=0.001)[0]
    fit = fit_constituents(
        y, z, nuisance=x, weights=weights, block_size=size, rtol=0.001
    )
    assert fit.rank == 8
    assert fit.degrees_of_freedom == np.count_nonzero(weights) - 8
    c = fit.coefficients
    assert_allclose(np.r_[fit.nuisance, c.real, c.imag], expected, atol=TOL, rtol=0)
    assert_allclose(
        fit.covariance, np.linalg.inv(design.T @ design), rtol=TOL, atol=1e-15
    )


def test_new_origin_and_order():
    y, z, x, _ = levels()
    original = fit_constituents(y, z, nuisance=x)
    order = [2, 0, 1]
    # Move time origin forward by one eighth of a day.
    rotation = np.exp(2j * np.pi * np.array([1, 1.93, 5]) / 8)
    shifted = fit_constituents(y, (z * rotation.conj())[:, order], nuisance=x)
    assert_allclose(
        shifted.coefficients,
        (original.coefficients * rotation)[order],
        atol=TOL,
        rtol=0,
    )
    a = np.diag(rotation.real)[order]
    b = np.diag(rotation.imag)[order]
    transform = np.eye(8)
    transform[2:, 2:] = np.block([[a, -b], [b, a]])
    assert_allclose(
        shifted.covariance,
        transform @ original.covariance @ transform.T,
        atol=1e-15,
        rtol=TOL,
    )


def test_working_storage():
    y, z, x, _ = levels()

    def peak(n):
        tracemalloc.start()
        try:
            fit_constituents(y[:n], z[:n], nuisance=x[:n], block_size=64)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    # Allow interpreter overhead well below the 635760-byte dense system.
    assert peak(8830) < peak(512) + 131072
