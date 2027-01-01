"""Supplied harmonics with Greenwich phase lags."""

import math

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.earth import synthesise_constituents

WAVES = ("O1", "M2")


def predict(c, z, **kwargs):
    return synthesise_constituents(c, z, waves=WAVES, phasor_waves=WAVES, **kwargs)


@pytest.mark.parametrize("coefficient,expected", [(1, 0.6), (1j, -0.8), (0, 0)])
def test_scalar_quadrature(coefficient, expected):
    signal = synthesise_constituents(
        np.array([coefficient]) * u.mm,
        np.array([0.6 + 0.8j]),
        waves=["O1"],
        phasor_waves=["O1"],
    )
    assert np.ndim(signal.magnitude) == 0
    assert signal.units == u.mm
    assert signal.magnitude == expected


@pytest.mark.parametrize("size", [1, 3, 100])
def test_modulated_lags(size):
    # Independent amplitude/lag formula, repeated epochs and reversed columns.
    g = np.array([[12, 310], [180, 90], [12, 310], [90, 180]])
    phase = np.deg2rad(g) + np.array([0.3, -0.1])
    z = [0.95, 1.1] * np.exp(1j * phase)
    c = np.array([2, 5]) * np.exp(-1j * np.array([0.7, 1.4]))
    expected = [1.9 * math.cos(a - 0.7) + 5.5 * math.cos(b - 1.4) for a, b in phase]
    signal = synthesise_constituents(
        c * u.microgal,
        z.reshape(2, 2, 2)[..., ::-1],
        waves=WAVES,
        phasor_waves=WAVES[::-1],
        block_size=size,
    )
    assert signal.units == u.microgal
    # Include argument subtraction and trig rounding at the amplitude scale.
    np.testing.assert_allclose(
        signal.magnitude,
        np.reshape(expected, (2, 2)),
        rtol=0,
        atol=16 * np.finfo(float).eps * 7.4,
    )


def test_keep_small_product_across_cancelling_waves():
    c = np.array([2**60 + 1j, -(2**60)]) * u.m
    z = np.array([[1 - 1j, 1], [1, 1], [1 + 1j, 1]])
    np.testing.assert_array_equal(predict(c, z).magnitude, [1, 0, -1])


@pytest.mark.parametrize("names", [(), ("O1", "O1"), ("O1", "K1"), ("O1", ""), "O1"])
def test_wave_identity(names):
    with pytest.raises((TypeError, ValueError)):
        synthesise_constituents(
            np.ones(2) * u.m, np.ones(2), waves=WAVES, phasor_waves=names
        )


@pytest.mark.parametrize("size", [True, 0, -1, 1.5])
def test_block_size(size):
    with pytest.raises(ValueError):
        predict(np.ones(2) * u.m, np.ones(2), block_size=size)


@pytest.mark.parametrize(
    "c,z",
    [
        (np.ones(2), np.ones(2)),
        (u.Quantity(np.ones(2), u.degC), np.ones(2)),
        (np.ones((1, 2)) * u.m, np.ones(2)),
        (np.ones(2) * u.m, np.ones((2, 1))),
        (np.ones(2) * u.m, np.ones(2) * u.rad),
        (np.ones(2) * u.m, np.ma.array([1, 2], mask=[False, True])),
        (np.array([1, np.nan]) * u.m, np.ones(2)),
        (np.ones(2) * u.m, np.array([[1, 2], [1, np.inf * 1j]])),
    ],
)
def test_invalid_inputs(c, z):
    with pytest.raises((ValueError, TypeError)):
        predict(c, z, block_size=1)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_unrepresentable_products(scale):
    with np.errstate(all="ignore"), pytest.raises(FloatingPointError):
        predict(np.full(2, scale) * u.m, np.full(2, scale))
