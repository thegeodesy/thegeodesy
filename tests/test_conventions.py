"""Check adopted values in their stated units before conversion."""

from dataclasses import FrozenInstanceError

import pytest

from thegeodesy import u
from thegeodesy.conventions import constants, tide_system


@pytest.mark.parametrize(
    ("symbol", "unit", "number", "status", "uncertainty"),
    [
        ("c", u.m / u.s, 299792458, "defining", 0),
        ("G", u.m**3 / u.kg / u.s**2, 6.67430e-11, "estimated", 0.00015e-11),
        ("g0", u.m / u.s**2, 9.80665, "adopted", 0),
        ("omega", u.rad / u.s, 7292115e-11, "adopted", 0),
    ],
)
def test_definitions(symbol, unit, number, status, uncertainty):
    definition = constants.info(symbol)
    nominal = getattr(constants, symbol)

    assert symbol in dir(constants)
    assert definition.source.startswith("https://") and definition.edition
    assert nominal.units == definition.unit == unit
    assert nominal.magnitude == definition.value == number
    assert definition.status == status
    assert definition.standard_uncertainty == uncertainty
    with pytest.raises(FrozenInstanceError):
        definition.value = 0

    nominal.magnitude[...] = 0
    assert getattr(constants, symbol).magnitude == number


def test_unknown_constant():
    with pytest.raises(KeyError):
        constants.info("g")
    with pytest.raises(AttributeError):
        _ = constants.g


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Mean Tide", "mean-tide"),
        ("ZERO-TIDE", "zero-tide"),
        ("tide free", "tide-free"),
        ("  Field log A ", "Field log A"),
    ],
)
def test_declared_system(label, expected):
    assert tide_system(label) == expected


@pytest.mark.parametrize("label", ["", "   ", None, 0])
def test_missing_system(label):
    with pytest.raises(ValueError, match="tide_system"):
        tide_system(label)
