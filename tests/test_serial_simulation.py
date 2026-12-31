"""Block continuation, independent restarts and storage limits."""

import tracemalloc
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pint
import pytest

from thegeodesy import u
from thegeodesy.analysis.serial import ExponentialNoise, SerialState

MODEL = ExponentialNoise(1, 2, "m")


def test_limiting_lags():
    # At 1e-20 s the next term in the variance series is below double
    # precision. Allow four rounding steps in the leading square root.
    errors, _ = MODEL.simulate([0, 1e-20, 1000], state=None, innovations=[0, 1, -1])
    assert errors[1] == pytest.approx(2 * np.sqrt(2e-20), rel=1e-15, abs=0)
    assert errors[2] == -2


@pytest.mark.parametrize("size", [1, 3])
def test_file_split_and_reinstallation(size):
    times = np.array([0, 0.2, 1, 1.01, 4, 7, 9])
    draws = np.array([1, -2, 0, 3, 1, -1, 2])
    expected, end = MODEL.simulate(times, state=None, innovations=draws)
    state = None
    blocks = []
    for i in range(0, len(times), size):
        block, state = MODEL.simulate(
            times[i : i + size], state=state, innovations=draws[i : i + size]
        )
        blocks.append(block)
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
    assert end == state

    fresh, _ = MODEL.simulate(times[3:], state=None, innovations=draws[3:])
    assert fresh[0] == 6
    assert fresh[0] != expected[3]


def test_generator():
    draws = np.random.default_rng(42).standard_normal(3)
    expected, _ = MODEL.simulate([0, 1, 2], state=None, innovations=draws)
    actual, _ = MODEL.simulate([0, 1, 2], state=None, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "times", [[], [1, 1], [1, 0], [np.nan], [np.inf], [[1]], ["1"]]
)
def test_invalid_epochs(times):
    with pytest.raises(ValueError):
        MODEL.simulate(times, state=None, innovations=np.ones(len(times)))


def test_invalid_continuation():
    _, state = MODEL.simulate([1], state=None, innovations=[0])
    with pytest.raises(ValueError, match="increase"):
        MODEL.simulate([1], state=state, innovations=[0])
    with pytest.raises(ValueError, match="model"):
        ExponentialNoise(1, 2, "cm").simulate([2], state=state, innovations=[0])


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"innovations": [np.nan]},
        {"innovations": [1, 2]},
        {"rng": 42},
        {"rng": np.random.default_rng(1), "innovations": [1]},
    ],
)
def test_invalid_driver(inputs):
    with pytest.raises(ValueError):
        MODEL.simulate([0], state=None, **inputs)


def peak_bytes(count):
    times = np.arange(512)
    draws = np.ones(512)
    state = None
    tracemalloc.start()
    try:
        for i in range(count):
            _, state = MODEL.simulate(times + 512 * i, state=state, innovations=draws)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_bounded_storage():
    short = peak_bytes(2)
    long = peak_bytes(64)
    # A dense block needs 2 MiB. Retaining even one double per sample
    # would add 248 KiB. Allow 64 KiB of allocator variation.
    assert max(short, long) < 512 * 1024
    assert long < short + 64 * 1024


def test_innovation_below_normalised_lag_range():
    model = ExponentialNoise(1e300, 1e150, "m")
    errors, _ = model.simulate([0, 1e-30], state=None, innovations=[0, 1])
    # The leading variance is 2 sigma² dt / tau = 2e-30 m². The relative
    # correction is about 1e-330, so only arithmetic rounding matters.
    assert errors[1] == pytest.approx(np.sqrt(2e-30), rel=1e-15, abs=0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    ("sigma", "lag", "initial", "draw"),
    [(1e150, 800, 1, 0), (1e-300, 1e-100, 0, 1e100), (1e200, 1e-300, 0, 1e150)],
)
def test_extreme_response_and_continuation(sigma, lag, initial, draw, sign):
    model = ExponentialNoise(1, sigma, "m")
    inputs = [sign * initial, sign * draw]
    # Retain over 40 digits after subtracting nearly equal exponentials.
    with localcontext() as context:
        context.prec = 350
        decay = Decimal(-lag).exp()
        increment = (1 - decay**2).sqrt()
        expected = Decimal(sigma) * (
            Decimal(inputs[0]) * decay + Decimal(inputs[1]) * increment
        )

    whole, end = model.simulate([0, lag], state=None, innovations=inputs)
    first, state = model.simulate([0], state=None, innovations=inputs[:1])
    second, resumed = model.simulate([lag], state=state, innovations=inputs[1:])
    assert first[0] == whole[0] == sigma * inputs[0]
    assert resumed == end
    assert second[0] == whole[1] == end.error
    # Allow a few binary64 roundings, with no absolute floor for tiny errors.
    assert whole[1] == pytest.approx(float(expected), rel=1e-15, abs=0)
    if initial:
        covariance = model.covariance(lag, same_segment=True)
        assert first[0] * second[0] == pytest.approx(covariance, rel=1e-15, abs=0)


@pytest.mark.parametrize("sigma", [1.7e308, 1.7e-300])
@pytest.mark.parametrize("sign", [-1, 1])
def test_cancelling_innovation(sigma, sign):
    model = ExponentialNoise(1, sigma, "m")
    lag = np.log(2)
    draws = [sign, -1.5 * sign, 0]
    # At half retention the innovation coefficient is sqrt(3)/2.
    # Allow rounding of the lag and coefficient, with no absolute floor.
    expected = sign * sigma * (0.5 - 0.75 * np.sqrt(3))
    whole, end = model.simulate([0, lag, 2 * lag], state=None, innovations=draws)
    assert whole[1] == pytest.approx(expected, rel=2e-13, abs=0)
    _, state = model.simulate([0], state=None, innovations=draws[:1])
    second, state = model.simulate([lag], state=state, innovations=draws[1:2])
    last, resumed = model.simulate([2 * lag], state=state, innovations=[0])
    assert second[0] == whole[1] == state.error
    assert last[0] == whole[2] == second[0] / 2
    assert resumed == end


@pytest.mark.parametrize("draws", [[2], [0, -2], [1, 1]])
def test_unrepresentable_error(draws):
    model = ExponentialNoise(1, 1.7e308, "m")
    with pytest.raises(OverflowError):
        model.simulate(np.arange(len(draws)), state=None, innovations=draws)


def test_zero_error_at_large_scale():
    model = ExponentialNoise(1, 1.7e308, "m")
    errors, state = model.simulate([0, 1], state=None, innovations=[0, 0])
    np.testing.assert_array_equal(errors, 0)
    assert state.error == 0


@pytest.mark.parametrize("hidden", [1, 5])
def test_missing_samples(hidden):
    model = ExponentialNoise(2, 3, "m")
    masked = np.ma.array(hidden, mask=True)
    rng = np.random.default_rng(42)
    initial = rng.bit_generator.state
    for values in (np.ma.array([0, hidden], mask=[False, True]), [0, masked]):
        with pytest.raises(ValueError, match="masked"):
            model.simulate(values, state=None, innovations=[1, 0])
        with pytest.raises(ValueError, match="masked"):
            model.simulate(values, state=None, rng=rng)
        with pytest.raises(ValueError, match="masked"):
            model.simulate([0, 1], state=None, innovations=values)
    for state in (SerialState(model, masked, 1), SerialState(model, 0, masked)):
        with pytest.raises(ValueError, match="masked"):
            model.simulate([6], state=state, rng=rng)
    for times in ([0, True], [0, np.ma.masked], [0, np.nan]):
        with pytest.raises(ValueError):
            model.simulate(times, state=None, rng=rng)
    assert rng.bit_generator.state == initial


@pytest.mark.parametrize("draw", [1, -1, -1e300])
@pytest.mark.parametrize(
    ("step", "tau", "sigma"),
    [
        (5e-324, 1e308, 1e308),
        (5e-324, 1e308, 1e-5),
        (np.finfo(float).tiny, 1e308, 1e100),
        (1.0, 4.0, 2.0),
        (1e307, 4e307, 2.0),
    ],
)
def test_scaled_innovation(step, tau, sigma, draw):
    # Use the actual binary seconds. At tiny ratios the omitted relative
    # term is below 1e-600. Otherwise evaluate the full variance directly.
    ratio = Decimal(float(step)) / Decimal(tau)
    variance = 2 * ratio if ratio < Decimal("1e-600") else 1 - (-2 * ratio).exp()
    expected = float(Decimal(sigma) * Decimal(draw) * variance.sqrt())
    model = ExponentialNoise(tau, sigma, "m")
    whole, end = model.simulate([0, step], state=None, innovations=[0, draw])
    _, state = model.simulate([0], state=None, innovations=[0])
    block, resumed = model.simulate([step], state=state, innovations=[draw])
    assert resumed == end
    assert block[0] == end.error == whole[1]
    # Compare after final binary64 rounding, including subnormal outputs.
    assert whole[1] == pytest.approx(expected, rel=2e-13, abs=0)


def test_duration_is_not_plain_seconds():
    duration = np.timedelta64(1, "ns")
    rng = np.random.default_rng(42)
    initial = rng.bit_generator.state
    with pytest.raises(ValueError):
        MODEL.covariance(duration, same_segment=True)
    with pytest.raises(ValueError):
        MODEL.simulate([0, duration], state=None, rng=rng)
    with pytest.raises(ValueError):
        MODEL.simulate([2], state=SerialState(MODEL, duration, 0), rng=rng)
    assert rng.bit_generator.state == initial


def test_equivalent_error_units_at_minimum_step():
    times = [0, 5e-324]
    draws = [0, -1e300]
    metres, _ = ExponentialNoise(1e308, 1e-5, "m").simulate(
        times, state=None, innovations=draws
    )
    mm, _ = ExponentialNoise(1e308, 1e-2, "mm").simulate(
        times, state=None, innovations=draws
    )
    assert metres[1] < 0
    assert mm[1] == pytest.approx(1000 * metres[1], rel=2e-13, abs=0)


def test_plain_vectors_before_conversion():
    other = pint.UnitRegistry()
    rng = np.random.default_rng(29)
    initial = rng.bit_generator.state
    model = ExponentialNoise(1, 1, "m")
    _, state = model.simulate([-1], state=None, innovations=[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for values in (
            [0, 1] * u.ms,
            [0, 1] * u.m,
            [0, 1] * other.s,
            [0, 1] * other.dimensionless,
            [0, 1 * u.ms],
            [0, other.Quantity(1)],
            [0, np.array(True)],
            [0, np.array(np.timedelta64(1, "s"))],
            [0, np.array(np.datetime64("2000-01-01"))],
            [0, np.array(1j)],
            [0, np.array(np.inf)],
            [0, np.array("1")],
        ):
            with pytest.raises(ValueError):
                model.simulate(values, state=None, innovations=[1, 0])
            with pytest.raises(ValueError):
                model.simulate(values, state=state, rng=rng)
            with pytest.raises(ValueError):
                model.simulate([0, 1], state=state, innovations=values)
    assert rng.bit_generator.state == initial
    assert state == SerialState(model, -1, 1)


def test_plain_scalars_and_continuation():
    class Labelled(float):
        unit = "s"

    rng = np.random.default_rng(9)
    initial = rng.bit_generator.state
    for value in (Labelled(1), 1 * u.s, np.array(True), np.array(1, dtype=object)):
        with pytest.raises(ValueError):
            ExponentialNoise(value, 1, "m")
        with pytest.raises(ValueError):
            ExponentialNoise(1, value, "m")
        with pytest.raises(ValueError):
            MODEL.covariance(value, same_segment=False)
        for state in (SerialState(MODEL, value, 1), SerialState(MODEL, 0, value)):
            with pytest.raises(ValueError):
                MODEL.simulate([2], state=state, rng=rng)
    assert rng.bit_generator.state == initial

    model = ExponentialNoise(1, 1, "m")
    _, state = model.simulate([np.array(0)], state=None, innovations=[1])
    errors, _ = model.simulate(
        [np.array(0.001), np.int64(1)], state=state, innovations=[0, np.array(0.0)]
    )
    np.testing.assert_allclose(errors, np.exp([-0.001, -1]), rtol=1e-15, atol=0)
