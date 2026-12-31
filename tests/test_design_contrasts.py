"""Synthetic simultaneous scalar readings in metres, later index minus earlier."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.analysis.design import inspect_design


@pytest.mark.parametrize("change", [np.eye(3), np.eye(3)[:, [2, 0, 1]] * [-8, 0.25, 2]])
def test_missing_datum(change):
    # x = change @ z. Allow 128 rounding units for the small scaled SVD,
    # coordinate transforms, QR and projection of unit-sized vectors.
    atol = 128 * np.finfo(float).eps
    design = np.array([[-1, 1, 0], [0, -1, 1]])
    # Independent Helmert contrasts and the common translation.
    reference = np.array([[1, -1, 0], [1, 1, -2]]) / np.sqrt([[2], [6]])
    common = np.ones((3, 3)) / 3

    result = inspect_design(design @ change)
    assert result.rank == 2
    assert result.null_space.shape == (3, 1)
    assert result.contrasts.shape == (2, 3)
    null, _ = np.linalg.qr(change @ result.null_space)
    rows = np.linalg.solve(change.T, result.contrasts.T)
    basis, _ = np.linalg.qr(rows)
    projector = basis @ basis.T

    assert_allclose(null @ null.T, common, atol=atol, rtol=0)
    assert_allclose(projector, reference.T @ reference, atol=atol, rtol=0)
    pair = np.array([-1, 0, 1])
    assert_allclose(projector @ pair, pair, atol=atol, rtol=0)
    single = np.array([1, 0, 0])
    assert_allclose(single - projector @ single, np.ones(3) / 3, atol=atol, rtol=0)
