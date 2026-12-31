"""Physical-height pressure controls and the shared pressure interface."""

import math

import numpy as np
import pint
import pytest
from numpy.testing import assert_allclose

from thegeodesy import u
from thegeodesy.earth import ReferencePressure, reference_pressure, ussa76_pressure


def test_pressure_at_one_kilometre_distinguishes_the_models():
    rounded = reference_pressure(physical_height=1 * u.km)
    standard = ussa76_pressure(geopotential_height=1000 * u.m)

    # The four-decimal exponent and the USSA76 constants differ by about
    # 0.049 Pa here. Allow only binary64 rounding of the two power laws.
    assert_allclose(rounded.pressure.magnitude, 89874.52152060672, rtol=2e-15)
    assert_allclose(standard.pressure.magnitude, 89874.57050221063, rtol=2e-15)


@pytest.mark.parametrize("preferred", [None, u.km, u.hPa])
@pytest.mark.parametrize("system", ["cgs", "imperial", "mks"])
@pytest.mark.parametrize(
    "model, pressure, slope",
    [
        (reference_pressure, 89874.52152060672, -10.90152577593119),
        (ussa76_pressure, 89874.57050221063, -10.90148217258753),
    ],
)
def test_pressure_with_registry_preferences(
    monkeypatch, system, preferred, model, pressure, slope
):
    angular = u.Quantity(1, u.m * u.radian)
    monkeypatch.setattr(u, "default_system", system)

    if preferred is not None:
        monkeypatch.setattr(u, "default_preferred_units", [preferred], raising=False)
        monkeypatch.setattr(u, "autoconvert_to_preferred", True)

    for height in (1 * u.km, u.Quantity(1000, u.m), u.Quantity(1000 / 0.3048, u.ft)):
        result = model(height)

        assert result.pressure.units == u.Pa
        assert result.height_derivative.units == u.Pa / u.m
        assert_allclose(result.pressure.magnitude, pressure, rtol=2e-15)
        assert_allclose(result.height_derivative.magnitude, slope, rtol=2e-15)

    with pytest.raises(ValueError, match="angular"):
        model(angular)
    assert u.default_system == system
    if preferred is not None:
        assert u.autoconvert_to_preferred
        assert u.default_preferred_units == [preferred]


def test_physical_height_limits_and_slope():
    result = reference_pressure([-2000, 0, 11000] * u.m)

    # Decimal evaluation of the power law and its derivative with the
    # exponent reduced by one. Allow for rounding the base before powering.
    assert_allclose(
        result.pressure.magnitude,
        [127773.8439451432, 101325, 22631.909794276615],
        rtol=2e-15,
    )
    assert_allclose(
        result.height_derivative.magnitude,
        [-14.49504416916257, -12.013192568974492, -3.568806164183245],
        rtol=2e-15,
    )


@pytest.mark.parametrize("height", [-500, 0, 1000, 5500, 10900])
def test_rounded_slope_by_central_difference(height):
    def pressure(h):
        return 101325 * math.pow((288.15 - 0.0065 * h) / 288.15, 5.2559)

    # With a 0.1 m step the cubic term contributes <2e-10 Pa/m.
    # Allow also for cancellation in subtracting pressures of order 1e5 Pa.
    step = 0.1
    expected = (pressure(height + step) - pressure(height - step)) / (2 * step)
    slope = reference_pressure(height * u.m).height_derivative

    assert_allclose(slope.magnitude, expected, atol=2e-9, rtol=0)


def test_signed_pressure_residuals():
    reference = reference_pressure(1 * u.km).pressure
    synthetic = [89774.52152060672, 89974.52152060672] * u.Pa

    # Synthetic pressure minus reference. Allow rounding through mmHg.
    residual = synthetic.to(u.mmHg) - reference

    assert_allclose(residual.m_as(u.Pa), [-100, 100], atol=1e-10, rtol=0)


@pytest.mark.parametrize("model", [reference_pressure, ussa76_pressure])
def test_pressure_units_shape_and_order(model):
    heights = np.array([1, -0.5, 0, 11, 1])
    result = model(heights * u.km)

    assert isinstance(result, ReferencePressure)
    assert result.pressure.units == u.Pa
    assert result.height_derivative.units == u.Pa / u.m
    assert result.pressure.shape == result.height_derivative.shape == heights.shape
    assert result.pressure.magnitude[2] == 101325
    assert np.all(result.pressure.magnitude > 0)
    assert np.all(result.height_derivative.magnitude < 0)
    for i, height in enumerate(heights):
        scalar = model(height * 1000 * u.m)
        for vector, value in zip(result, scalar, strict=True):
            assert value.shape == ()
            assert value.units == vector.units
            assert_allclose(vector.magnitude[i], value.magnitude, rtol=2e-15)


@pytest.mark.parametrize(
    "model, lower, upper",
    [(reference_pressure, -2000, 11000), (ussa76_pressure, -5000, 84852)],
)
def test_pressure_domain_after_conversion(model, lower, upper):
    model([lower / 1000, upper / 1000] * u.km)
    for height in (
        np.nextafter(float(lower), -np.inf),
        np.nextafter(float(upper), np.inf),
    ):
        with pytest.raises(ValueError, match="height"):
            model([0, height] * u.m)
    with pytest.raises(ValueError, match="height"):
        model((upper / 1000 + 1) * u.km)


@pytest.mark.parametrize("model", [reference_pressure, ussa76_pressure])
@pytest.mark.parametrize(
    "bad_height",
    [
        1 * u.s,
        1 * u.Pa,
        1 * u.m * u.radian,
        [] * u.m,
        [[0, 1]] * u.m,
        u.Quantity(np.ma.masked, u.m),
        u.Quantity(np.ma.array([0, 1], mask=[False, True]), u.km),
        u.Quantity([True, False], u.m),
        [0, 1j] * u.m,
        [0, np.nan] * u.m,
        [0, np.inf] * u.m,
        [0, -np.inf] * u.m,
    ],
)
def test_invalid_height_rejects_whole_input(model, bad_height):
    with pytest.raises(ValueError):
        model(bad_height)


@pytest.mark.parametrize("model", [reference_pressure, ussa76_pressure])
def test_height_requires_shared_quantity(model):
    with pytest.raises(TypeError):
        model(1)
    with pytest.raises(TypeError):
        model(1 * pint.UnitRegistry().metre)


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble has no extra precision",
)
@pytest.mark.parametrize(
    "model, lower, upper",
    [(reference_pressure, -2000, 11000), (ussa76_pressure, -5000, 84852)],
)
def test_pressure_limits_before_narrowing(model, lower, upper):
    for limit, direction in ((lower, -np.inf), (upper, np.inf)):
        endpoint = np.longdouble(limit)
        inside = np.nextafter(endpoint, -direction)
        outside = np.nextafter(endpoint, direction)
        valid = model(u.Quantity([endpoint, inside], u.m))
        assert np.all(valid.pressure.magnitude > 0)
        for invalid in (outside, [inside, endpoint, outside]):
            with pytest.raises(ValueError, match="height"):
                model(u.Quantity(invalid, u.m))
