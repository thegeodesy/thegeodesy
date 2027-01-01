"""Independent scalar references for the redescending location."""

from math import cos, pi, sin, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.analysis import AndrewsLocation, ConvergenceError, andrews_location

DATA = np.array([-5, -2, -1, 0, 1, 3, 4, 8, 32])


def test_symmetric_location_scale_weights_and_h1():
    # The central observation contributes to the derivative even though
    # its score vanishes. The two extreme observations contribute to n.
    fit = andrews_location([-100, -1, 0, 1, 100] * u.m)
    assert isinstance(fit, AndrewsLocation)
    assert fit.location.m_as(u.m) == 0
    assert fit.iterations == 1

    q = NormalDist().inv_cdf(0.75)
    t = q / 1.339
    assert t < pi < 100 * t
    assert fit.scale.m_as(u.m) == pytest.approx(1 / q, rel=1e-14)
    w = sin(t) / t
    np.testing.assert_allclose(fit.weights, [0, w, 1, w, 0], rtol=1e-14, atol=0)
    assert not fit.weights.flags.writeable

    slope = (1 + 2 * cos(t)) / 5
    variance = (1 + 2 * cos(t) ** 2) / 5 - slope**2
    k = 1 + variance / (5 * slope**2)
    expected = k * 1.339 * sin(t) / (q * slope * sqrt(10))
    assert fit.standard_error.m_as(u.m) == pytest.approx(expected, rel=1e-14)


def test_asymmetric_location_at_absolute_gravity():
    # Independent statsmodels RLM with AndrewWave(), intercept only,
    # MAD and H1, conv="coefs", tol=1e-13. Allow for our scale-relative
    # stopping criterion and one rounding of the absolute location.
    base = 981570000.0
    fit = andrews_location((base + DATA) * u.uGal)
    assert abs(fit.location.m_as(u.uGal) - base - 0.9128281942839217) < np.spacing(base)
    assert abs(fit.standard_error.m_as(u.uGal) - 1.4924066491059003) < 1e-11
    assert abs(fit.scale.m_as(u.uGal) - 4.318565542971009) < 1e-11
    assert fit.weights[-1] == 0
    assert abs(fit.weights[0] - 0.8346259440832507) < 1e-11


@pytest.mark.parametrize("factor", [-1.0, 1e-230, 1e230])
def test_scale_and_order(factor):
    fit = andrews_location((factor * DATA[::-1]) * u.m)
    ref = andrews_location(DATA * u.m)
    np.testing.assert_allclose(fit.weights[::-1], ref.weights, rtol=1e-11, atol=0)
    for name in ("location", "scale", "standard_error"):
        ratio = factor if name == "location" else abs(factor)
        actual = getattr(fit, name).m_as(u.cm) / ratio
        assert actual == pytest.approx(getattr(ref, name).m_as(u.cm), rel=1e-11)


@pytest.mark.parametrize(
    "data",
    [
        [1],
        [1, 1],
        [1, np.nan],
        [0, np.inf],
        [[1, 2]],
        [0, 0, 0, 0, 9],
        [2**60, 2**60 + 1],
    ],
)
def test_invalid_sample(data):
    with pytest.raises(ValueError):
        andrews_location(data * u.m)


def test_invalid_types_and_iteration_limit():
    for data in (
        DATA,
        u.Quantity([True, False], u.m),
        u.Quantity(np.ma.array([1, 2], mask=[0, 1]), u.m),
    ):
        with pytest.raises(TypeError):
            andrews_location(data)
    with pytest.raises(ValueError, match="linear"):
        andrews_location(u.Quantity([1, 2], u.degC))
    for limit in (True, 1.5):
        with pytest.raises(TypeError):
            andrews_location(DATA * u.m, max_iterations=limit)
    with pytest.raises(ValueError):
        andrews_location(DATA * u.m, max_iterations=0)
    with pytest.raises(ConvergenceError) as exc:
        andrews_location(DATA * u.m, max_iterations=1)
    assert exc.value.iterations == 1


def test_unresolved_cutoff():
    edge = 5 * pi * 1.339 / NormalDist().inv_cdf(0.75)
    with pytest.raises(ValueError, match="cutoff"):
        andrews_location([-edge, -5, 0, 5, edge] * u.m)


def test_unresolved_scale_after_rescaling():
    x = 2.0**-50
    with pytest.raises(ValueError, match="scale"):
        andrews_location([x, 2 * x, 3 * x, -(2.0**1023), 2.0**1023] * u.m)
