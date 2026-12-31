"""Check packed basis conversion against independent scale ratios."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy.numerics import Harmonics


@pytest.mark.parametrize("basis", ["4pi", "schmidt", "orthonormal"])
@pytest.mark.parametrize("phase", [False, True])
def test_packed_scaling(basis, phase):
    c = np.arange(1.0, 11.0)
    s = np.array([0.0, 0.0, -3, 0, 5, -6, 0, -8, 9, -10])
    idx = np.tril_indices(4)
    n, m = idx
    scale = np.ones(10)
    if basis == "schmidt":
        scale = 1 / np.sqrt(2 * n + 1)
    elif basis == "orthonormal":
        scale[:] = 1 / np.sqrt(4 * np.pi)
    if phase:
        scale *= (-1.0) ** m
    obj = Harmonics.from_packed(c, s, normalisation=basis, csphase=phase)
    # Single multiplication/division per term, binary64 roundoff.
    for got, want in zip((obj.cosine, obj.sine), (c * scale, s * scale), strict=True):
        assert_allclose(got, want, rtol=8 * np.finfo(float).eps, atol=0)
    tables = np.zeros((2, 4, 4))
    tables[0][idx], tables[1][idx] = c, s
    square = Harmonics.from_arrays(tables, normalisation=basis, csphase=phase)
    assert_array_equal(obj.cosine, square.cosine)
    assert_array_equal(obj.sine, square.sine)
    pc, ps = obj.packed(normalisation=basis, csphase=phase)
    assert_allclose(pc, c, rtol=8 * np.finfo(float).eps, atol=0)
    assert_allclose(ps, s, rtol=8 * np.finfo(float).eps, atol=0)
    sq = obj.arrays(normalisation=basis, csphase=phase)
    assert_array_equal(pc, sq[0][idx])
    assert_array_equal(ps, sq[1][idx])
    pc[:] = 0
    assert np.any(obj.cosine)


def test_packed_shapes_and_bound(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Square conversion must not be used")

    monkeypatch.setattr("thegeodesy.numerics._coefficients._scale", forbidden)
    # Degree 360 without square scale or square conversion.
    n = 360
    size = (n + 1) * (n + 2) // 2
    obj = Harmonics.from_packed(np.ones(size), np.zeros(size), normalisation="schmidt")
    assert obj.degree == n
    assert_allclose(obj.packed(normalisation="schmidt")[0], 1, rtol=2e-15)
    for c, s in (([1, 2], [0, 0]), ([1], [1]), ([[1]], [[0]]), ([1], [0, 0])):
        with pytest.raises(ValueError):
            Harmonics.from_packed(c, s)
    with pytest.raises(ValueError):
        obj.packed(normalisation="unnormalised")
    with pytest.raises(TypeError):
        obj.packed(csphase=1)
