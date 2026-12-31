"""Independent signed covariance and transpose controls."""

from decimal import Decimal, localcontext
from math import factorial

import numpy as np
import pytest
from numpy.testing import assert_allclose

from thegeodesy.numerics import Harmonics, harmonic_size, packed_basis_response


def test_correlated_sources_and_transpose():
    # Schmidt to 4pi, with Condon-Shortley phase. Two shared source columns.
    d = np.array([1, 1 / np.sqrt(3), -1 / np.sqrt(3)])
    D = np.diag(np.tile(d, 2))
    J = np.array([[1.0, -2], [0, 1], [2, 3], [0, 0], [0, 0], [-4, 1]])
    actual = np.column_stack(
        [
            np.concatenate(
                packed_basis_response(
                    v[:3], v[3:], normalisation="schmidt", csphase=True
                )
            )
            for v in J.T
        ]
    )
    expected = D @ J
    assert_allclose(actual, expected, rtol=2e-15, atol=0)
    assert_allclose(actual @ actual.T, D @ (J @ J.T) @ D.T, rtol=4e-15, atol=1e-15)
    sd = np.linalg.norm(J, axis=1)
    unsigned = np.concatenate(
        packed_basis_response(
            sd[:3],
            sd[3:],
            normalisation="schmidt",
            csphase=True,
            standard_deviation=True,
        )
    )
    assert_allclose(unsigned, np.sqrt(np.diag(actual @ actual.T)), rtol=3e-15)
    y = np.array([3.0, 1, 2, 0, 0, -2])
    adj = np.concatenate(
        packed_basis_response(y[:3], y[3:], normalisation="schmidt", csphase=True)
    )
    assert_allclose(y @ actual, adj @ J, atol=2e-15, rtol=3e-15)
    assert_allclose(
        np.concatenate(
            packed_basis_response(
                actual[:3, 0],
                actual[3:, 0],
                normalisation="schmidt",
                csphase=True,
                inverse=True,
            )
        ),
        J[:, 0],
        rtol=2e-15,
    )


def test_scaled_response_and_missing():
    # Odd-order conversion with a huge standalone reciprocal.
    n = 179
    x = np.zeros(harmonic_size(n))
    x[-1] = 1e-300
    with localcontext() as ctx:
        ctx.prec = 100
        factor = (Decimal(2 * (2 * n + 1)) / Decimal(factorial(2 * n))).sqrt()
        expected = float(-Decimal.from_float(x[-1]) / factor)
    c, s = packed_basis_response(x, None, normalisation="unnormalised", csphase=True)
    assert s is None
    assert_allclose(c[-1], expected, rtol=1e-13)
    assert_allclose(
        c,
        Harmonics.from_packed(
            x, np.zeros_like(x), normalisation="unnormalised", csphase=True
        ).cosine,
        rtol=0,
    )
    assert_allclose(
        packed_basis_response(
            x, None, normalisation="unnormalised", csphase=True, standard_deviation=True
        )[0][-1],
        abs(expected),
        rtol=1e-13,
    )
    with pytest.raises(ValueError, match="nonnegative"):
        packed_basis_response(-x, None, standard_deviation=True)
    with pytest.raises(ValueError, match="sine"):
        packed_basis_response(None, [1])
    with pytest.raises(ValueError, match="at least one"):
        packed_basis_response(None, None)


def test_response_with_separate_exponent():
    n = 359
    x = np.zeros(harmonic_size(n))
    powers = np.zeros(x.size, dtype=np.int32)
    x[-1], powers[-1] = 0.75, -2900
    with localcontext() as ctx:
        ctx.prec = 100
        f = (Decimal(2 * (2 * n + 1)) / Decimal(factorial(2 * n))).sqrt()
        expected = float(-Decimal(".75") * Decimal(2) ** -2900 / f)
    c, s = packed_basis_response(
        x,
        None,
        normalisation="unnormalised",
        csphase=True,
        exponents=(powers, np.zeros_like(powers)),
    )
    assert s is None
    assert_allclose(c[-1], expected, rtol=2e-13, atol=0)


def test_tiny_response_or_deviation_retains_information():
    step = np.nextafter(0.0, 1.0)
    kw = dict(normalisation="orthonormal")
    # Division by sqrt(4 pi) leaves one binary64 step from four.
    c, _ = packed_basis_response([4 * step], None, **kw)
    assert c[0] == step
    with pytest.raises(FloatingPointError, match="underflows"):
        packed_basis_response([step], None, standard_deviation=True, **kw)
    with pytest.raises(FloatingPointError, match="underflows"):
        packed_basis_response(None, [0, 0, -step], **kw)
    if np.finfo(np.longdouble).maxexp > 1024:
        tiny = np.array([-np.longdouble("1e-400")])
        with pytest.raises(FloatingPointError):
            packed_basis_response(tiny, None, standard_deviation=True)


def test_exponents_for_missing_channel():
    kw = dict(normalisation="unnormalised", exponents=([1], [0]))
    with pytest.raises(ValueError, match="Missing channels"):
        packed_basis_response(None, [0], **kw)
    c, s = packed_basis_response([0.5], None, **kw)
    assert c[0] == 1
    assert s is None
