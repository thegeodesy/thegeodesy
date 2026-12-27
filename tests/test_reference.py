"""Compare first-order propagation with GTC, installed only for verification."""

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.metrology import Quantity, QuantityState


def test_shared_calibration_and_correlated_height_transfer():
    gtc = pytest.importorskip("GTC")
    # Downward gravity in microgals at two upward heights in metres.
    # The adopted gradient is correlated with the scale of the height.
    gradient = gtc.ureal(-308, 2, independent=False)
    height = gtc.ureal(0.4, 0.003, independent=False)
    gtc.set_correlation(-0.25, gradient, height)
    zero = gtc.ureal(0, 1.5)
    first = gtc.ureal(100, 0.8) + zero
    second = gtc.ureal(101, 1.2) + zero
    control = [first + gradient * height, second - gradient * height, second - first]

    # Express the heterogeneous inputs in their respective numerical units
    # and restore the physical units on each component before multiplying.
    pair = Quantity([-308, 0.4], covariance=[[4, -0.0015], [-0.0015, 9e-6]])
    transfer = (pair[0] * u.uGal / u.m) * (pair[1] * u.m)
    offset = Quantity(0 * u.uGal, uncertainty=1.5)
    a = Quantity(100 * u.uGal, uncertainty=0.8) + offset
    b = Quantity(101 * u.uGal, uncertainty=1.2) + offset
    outputs = [a + transfer, b - transfer, b - a]
    result = Quantity.stack(QuantityState.capture(x).restore() for x in outputs)

    # Allow float64 eigensolver and summation roundoff at the scale of
    # the largest output, including near-zero covariance entries.
    np.testing.assert_allclose(
        result.nominal.m_as(u.uGal), [gtc.value(x) for x in control], rtol=0, atol=1e-13
    )
    np.testing.assert_allclose(
        result.covariance(result).m_as(u.uGal**2),
        [[gtc.get_covariance(x, y) for y in control] for x in control],
        rtol=0,
        atol=5e-14,
    )


def test_ratio_and_reused_frequency_standard():
    gtc = pytest.importorskip("GTC")
    length = gtc.ureal(0.25, 0.0001)
    time = gtc.ureal(0.2, 0.0002)
    reference = 2 * length / (time * time)

    distance = Quantity(25 * u.cm, uncertainty=0.1 * u.mm)
    duration = Quantity(200 * u.ms, uncertainty=0.2 * u.ms)
    acceleration = (2 * distance / (duration * duration)).to(u.m / u.s**2)

    # Fewer than twenty rounded elementary operations in either evaluation.
    np.testing.assert_allclose(
        [acceleration.nominal.magnitude, acceleration.uncertainty.std.magnitude],
        [gtc.value(reference), gtc.uncertainty(reference)],
        rtol=5e-15,
    )
