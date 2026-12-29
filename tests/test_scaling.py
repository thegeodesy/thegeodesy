"""Check the GM scaling law independently of epoch transformations."""

from decimal import Decimal

import numpy as np
import pytest

from thegeodesy import u
from thegeodesy.conventions import iers2010
from thegeodesy.metrology import Quantity
from thegeodesy.referencing import Epoch
from thegeodesy.referencing.scaling import tcg_to_tt_gm

_GM = u.m**3 / u.s**2
_RATE = 1 - Decimal("6.969290134e-10")


def test_earth_gm_scale_and_shared_uncertainty():
    tcg = Quantity(iers2010.GM_earth_tcg, uncertainty=800_000, name="Earth GM")
    tt = tcg_to_tt_gm(tcg)

    # IERS section 1.2 rounds the example after scaling. Compare against
    # the unrounded product with one last-place step for binary64 arithmetic.
    expected = float(Decimal(398_600_441_800_000) * _RATE)
    np.testing.assert_array_max_ulp(tt.nominal.m_as(_GM), expected, maxulp=1)
    assert abs(tt.nominal - iers2010.GM_earth_tt) < 50_000 * _GM

    std = float(Decimal(800_000) * _RATE)
    np.testing.assert_array_max_ulp(tt.uncertainty.std.m_as(_GM), std, maxulp=1)
    # A separate estimate with the right marginal uncertainty would have
    # zero cross-covariance. Allow another rounding step for the product.
    covariance = float(Decimal(800_000) ** 2 * _RATE)
    np.testing.assert_array_max_ulp(
        tt.covariance(tcg).m_as(_GM**2), covariance, maxulp=2
    )


def test_unresolved_measurement_stays_unresolved():
    tcg = Quantity(2 * _GM, name="GM")
    tt = tcg_to_tt_gm(tcg)
    assert tt.uncertainty.missing == ("GM",)
    assert tt.responses.keys() == tcg.responses.keys()


def test_small_rate_difference_survives_single_precision_input():
    unit = u.km**3 / u.s**2
    tcg = u.Quantity(np.array([1, 2], dtype=np.float32), unit)
    tt = tcg_to_tt_gm(tcg)

    assert isinstance(tt, u.Quantity)
    assert tt.units == unit
    np.testing.assert_array_equal(tcg.magnitude, [1, 2])
    np.testing.assert_array_max_ulp(
        tt.magnitude, [float(_RATE), float(2 * _RATE)], maxulp=1
    )


@pytest.mark.parametrize("value", [398600, Epoch(2451545, scale="tt")])
def test_requires_physical_quantity(value):
    with pytest.raises(TypeError):
        tcg_to_tt_gm(value)


@pytest.mark.parametrize(
    "value",
    [1 * u.s, 2 * u.m, 9.8 * u.m / u.s**2, iers2010.W0, iers2010.G, 1 * _GM / u.deg],
)
def test_only_scales_gravitational_parameters(value):
    with pytest.raises(ValueError):
        tcg_to_tt_gm(value)


@pytest.mark.parametrize(
    "value",
    [0, -1, np.inf, np.nan, 1j, [], [[1, 2]], np.array([True]), np.array(["1"])],
)
def test_invalid_parameter(value):
    with pytest.raises(ValueError):
        tcg_to_tt_gm(u.Quantity(value, _GM))
