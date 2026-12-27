"""SI scale, angle conventions and registry isolation."""

import numpy as np
import pint
import pytest

from thegeodesy import metrology, u
from thegeodesy.metrology import magnitude_in


def test_shared_registry():
    assert u is metrology.u
    assert isinstance(u, pint.UnitRegistry)
    other = pint.UnitRegistry()
    with pytest.raises(TypeError, match="registry"):
        magnitude_in(1 * other.m, u.m)
    with pytest.raises(TypeError, match="registry"):
        magnitude_in(1 * u.m, other.m)
    with pytest.raises(TypeError, match="registry"):
        magnitude_in(1, u.m)


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (1 * u.mGal, u.m / u.s**2, 1e-5),
        (1 * u.uGal, u.m / u.s**2, 1e-8),
        (1 * u.gpu, u.m**2 / u.s**2, 10),
        (1 * u.E, u.s**-2, 1e-9),
        (1 * u.mE, u.s**-2, 1e-12),
        (1 * u.uE, u.s**-2, 1e-15),
        (-308 * u.uGal / u.m, u.Eotvos, -3080),
        (1 * u.ppb, u.dimensionless, 1e-9),
        (1 * u.rev, u.rad, 2 * np.pi),
        (1 * u.mas, u.rad, np.pi / 648000000),
        (1 * u.mmHg, u.Pa, 133.322387415),
        (1 * u.mbar, u.hPa, 1),
        (u.Quantity(20, u.degC), u.K, 293.15),
        (2 * u.delta_degC, u.K, 2),
    ],
)
def test_scales(value, unit, expected):
    # Allow roundoff in chained prefix and rational scale conversions.
    np.testing.assert_allclose(magnitude_in(value, unit), expected, rtol=2e-15, atol=0)


def test_explicit_angles_and_case_sensitive_gravity():
    for ratio in (1 * u.dimensionless, 50 * u.percent, 1 * u.count):
        with pytest.raises(ValueError, match="angle"):
            magnitude_in(ratio, u.deg)
    with pytest.raises(ValueError, match="Cannot convert"):
        magnitude_in(1 * u.mgal, u.mGal)


def test_numerical_boundary_retains_shape_and_imaginary_perturbations():
    values = np.arange(6).reshape(2, 3) + 1e-24j
    converted = magnitude_in(values * u.cm, u.m)
    assert converted.shape == (2, 3)
    np.testing.assert_allclose(converted.real, values.real / 100, rtol=1e-15)
    np.testing.assert_allclose(converted.imag, 1e-26, rtol=1e-15)
