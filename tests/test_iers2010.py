"""Check the updated IERS standards and the conventional IHRS reference."""

from decimal import Decimal
from math import ulp

import pytest

from thegeodesy import u
from thegeodesy.conventions import constants, iers2010
from thegeodesy.conventions.constants import ConstantCollection

_GM = u.m**3 / u.s**2
_RATIO = u.dimensionless

# IERS Conventions (2010) v1.3.0, Table 1.1, updated November 2017.
# The columns give the published value, unit, uncertainty and status.
_STANDARDS = {
    "c": (299_792_458, u.m / u.s, 0, "defining"),
    "k": (1.720209895e-2, _RATIO, 0, "defining"),
    "L_G": (6.969290134e-10, _RATIO, 0, "defining"),
    "L_B": (1.550519768e-8, _RATIO, 0, "defining"),
    "TDB0": (-6.55e-5, u.s, 0, "defining"),
    "theta0": (0.7790572732640, u.rev, 0, "defining"),
    "dtheta_dt": (1.00273781191135448, u.rev / u.day, 0, "defining"),
    "G": (6.67428e-11, _GM / u.kg, 6.7e-15, "estimated"),
    "GM_sun": (1.32712442099e20, _GM, 1e10, "derived"),
    "J2_sun": (2.0e-7, _RATIO, None, "adopted"),
    "mu": (0.0123000371, _RATIO, 4e-10, "estimated"),
    "GM_earth_tcg": (398_600_441_800_000, _GM, 800_000, "estimated"),
    "a": (6_378_136.6, u.m, 0.1, "estimated"),
    "J2_earth": (1.0826359e-3, _RATIO, 1e-10, "estimated"),
    "rf": (298.25642, _RATIO, 0.00001, "estimated"),
    "ge": (9.7803278, u.m / u.s**2, 1e-6, "estimated"),
    "W0": (62_636_853.4, u.m**2 / u.s**2, 0.02, "estimated"),
    "R0": (6_363_672.6, u.m, 0.1, "derived"),
    "H": (3273795e-9, _RATIO, 1e-9, "estimated"),
    "eps0": (84381.406, u.arcsec, 0.001, "estimated"),
    "au": (149_597_870_700, u.m, 3, "estimated"),
    "L_C": (1.48082686741e-8, _RATIO, 2e-17, "estimated"),
}

# Table 6.3 gives the elastic and real anelastic zonal potential responses.
# Section 7.1.1 gives the nominal in-phase displacement coefficients.
_TIDES = {
    "k2": (0.29525, _RATIO, 0, "adopted"),
    "k20": (0.30190, _RATIO, 0, "adopted"),
    "h2": (0.6078, _RATIO, 0, "adopted"),
    "l2": (0.0847, _RATIO, 0, "adopted"),
}

_PUBLISHED = _STANDARDS | _TIDES
_SYMBOLS = [*_PUBLISHED, "GM_earth_tt", "W0_IHRF"]
_SCALES = {
    "theta0": "UT1",
    "dtheta_dt": "UT1",
    "GM_sun": "TCB",
    "GM_earth_tcg": "TCG",
    "GM_earth_tt": "TT",
    "au": "TDB",
}
_TIDE_SYSTEMS = {
    "a": "zero-tide",
    "J2_earth": "zero-tide",
    "rf": "zero-tide",
    "ge": "zero-tide",
    "W0_IHRF": "mean-tide",
}


@pytest.mark.parametrize("name", _SYMBOLS)
def test_nominal_quantity_and_conventions(name):
    record = iers2010.info(name)
    quantity = getattr(iers2010, name)

    assert name in dir(iers2010)
    assert isinstance(quantity, u.Quantity)
    assert quantity.units == record.unit
    assert quantity.magnitude == record.value
    assert record.scale == _SCALES.get(name)
    assert record.tide_system == _TIDE_SYSTEMS.get(name)
    if name != "W0_IHRF":
        assert record.edition == "IERS Conventions (2010) v1.3.0"

    quantity.magnitude[...] = 0
    assert getattr(iers2010, name).magnitude == record.value


@pytest.mark.parametrize("name", _PUBLISHED)
def test_published_definitions(name):
    value, unit, uncertainty, status = _PUBLISHED[name]
    record = iers2010.info(name)

    assert record.value == value
    assert record.unit == unit
    assert record.standard_uncertainty == uncertainty
    assert record.status == status
    if name in _STANDARDS:
        assert "Table 1.1" in record.source
    elif name in {"k2", "k20"}:
        assert "Table 6.3" in record.source
    else:
        assert "7.1.1" in record.source


def test_earth_gm_common_estimate():
    tcg = iers2010.info("GM_earth_tcg")
    tt = iers2010.info("GM_earth_tt")

    assert tt.source == tcg.source
    assert "Ries" in tcg.source
    assert tt.status == "derived"
    assert tt.unit == _GM

    # Section 1.2 rounds the TT value to the nearest 10^5 m³/s².
    rate = 1 - Decimal("6.969290134e-10")
    scaled = Decimal(398_600_441_800_000) * rate
    assert tt.value == 398_600_441_500_000
    assert abs(scaled - Decimal(tt.value)) < 50_000

    # Allow one binary64 rounding step for forming the rate and multiplying.
    expected = float(Decimal(800_000) * rate)
    assert abs(tt.standard_uncertainty - expected) <= ulp(expected)


def test_conventional_potential_and_geoid_estimate():
    estimate = iers2010.info("W0")
    reference = iers2010.info("W0_IHRF")

    assert reference.edition == "IAG 2015 Resolution No. 1"
    assert reference.status == "adopted"
    assert reference.unit == estimate.unit
    assert reference.value == estimate.value
    assert reference.standard_uncertainty == 0
    assert "10.1007/s00190-016-0913-x" in estimate.source
    assert "iag-aig.org" in reference.source


def test_degree_two_aliases():
    numbers = iers2010.DEGREE2_LOVE_NUMBERS
    assert isinstance(numbers, ConstantCollection)
    assert set(numbers) == {"k", "l", "h"}
    for alias, name in (("k", "k2"), ("l", "l2"), ("h", "h2")):
        assert numbers.info(alias) == iers2010.info(name)
        numbers[alias].magnitude[...] = 0
        assert numbers[alias].magnitude == _TIDES[name][0]


def test_exports_are_separate_from_defaults():
    assert set(iers2010.__all__) == {"info", "DEGREE2_LOVE_NUMBERS", *_SYMBOLS}
    assert iers2010.G != constants.G
    with pytest.raises(KeyError):
        iers2010.info("GM_earth")
    with pytest.raises(AttributeError):
        _ = iers2010.GM_earth
