"""Synthetic scalar errors in metres, with elapsed times in seconds."""

from decimal import Decimal

import numpy as np
import pytest

from thegeodesy.analysis.serial import ExponentialNoise

TIMES = np.array([0, 0.25, 2, 3, 8.5])
SEGMENT = np.array([0, 0, 0, 1, 1])
# Allow accumulated double rounding in five-term products and Cholesky
# decomposition at a covariance scale of up to 9 square metres.
ATOL = 5e-14


def dense(sigma, tau):
    distance = np.abs(np.subtract.outer(TIMES, TIMES))
    return sigma**2 * np.exp(-distance / tau) * np.equal.outer(SEGMENT, SEGMENT)


def responses(model):
    # Drive each independent innovation in turn, restarting at sample 3.
    columns = []
    for impulse in np.eye(len(TIMES)):
        first, _ = model.simulate(TIMES[:3], state=None, innovations=impulse[:3])
        second, _ = model.simulate(TIMES[3:], state=None, innovations=impulse[3:])
        columns.append(np.concatenate((first, second)))
    return np.column_stack(columns)


def test_irregular_covariance_and_shared_innovations():
    left = ExponentialNoise(4, 2, "m")
    right = ExponentialNoise(1, 3, "m")
    a, b = responses(left), responses(right)
    expected = dense(2, 4)
    pairs = [
        [
            left.covariance(t - s, same_segment=i == j)
            for s, j in zip(TIMES, SEGMENT, strict=True)
        ]
        for t, i in zip(TIMES, SEGMENT, strict=True)
    ]
    np.testing.assert_allclose(pairs, expected, atol=ATOL, rtol=0)
    np.testing.assert_allclose(a @ a.T, expected, atol=ATOL, rtol=0)
    np.testing.assert_array_equal((a @ a.T)[:3, 3:], 0)

    # Positive diagonal fixes the orientation of the causal innovation basis.
    l1 = np.linalg.cholesky(expected)
    l2 = np.linalg.cholesky(dense(3, 1))
    np.testing.assert_allclose(a, l1, atol=ATOL, rtol=0)
    np.testing.assert_allclose(a @ b.T, l1 @ l2.T, atol=ATOL, rtol=0)


def test_half_covariance():
    model = ExponentialNoise(4, 2, "m")
    assert model.covariance(-4 * np.log(2), same_segment=True) == pytest.approx(
        2, abs=2e-15
    )


@pytest.mark.parametrize("tau", [0, -1, np.inf, np.nan, True])
def test_invalid_time_scale(tau):
    with pytest.raises(ValueError):
        ExponentialNoise(tau, 1, "m")


@pytest.mark.parametrize("sigma,unit", [(-1, "m"), (np.inf, "m"), (1, " ")])
def test_invalid_scale_or_unit(sigma, unit):
    with pytest.raises(ValueError):
        ExponentialNoise(1, sigma, unit)


@pytest.mark.parametrize(("sigma", "lag"), [(1e160, 100), (1e150, 800)])
def test_finite_covariance_at_extreme_scales(sigma, lag):
    # Decimal retains both the large variance and the small correlation.
    expected = Decimal(str(sigma)) ** 2 * Decimal(-lag).exp()
    actual = ExponentialNoise(1, sigma, "m").covariance(lag, same_segment=True)
    # Allow a few binary64 roundings without accepting zero for small results.
    assert actual == pytest.approx(float(expected), rel=1e-15, abs=0)


def test_masked_parameters_and_lag():
    missing = np.ma.array(1.0, mask=True)
    with pytest.raises(ValueError, match="masked"):
        ExponentialNoise(missing, 1, "m")
    with pytest.raises(ValueError, match="masked"):
        ExponentialNoise(1, missing, "m")
    for same in (True, False):
        with pytest.raises(ValueError, match="masked"):
            ExponentialNoise(1, 1, "m").covariance(missing, same_segment=same)
