"""Check adopted values in their stated units before conversion."""

import pickle
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pint
import pytest

from thegeodesy import u
from thegeodesy.conventions import constants, tide_system
from thegeodesy.conventions.constants import ConstantCollection, ConstantInfo
from thegeodesy.metrology import magnitude_in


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
    assert definition.scale is None and definition.tide_system is None
    with pytest.raises(FrozenInstanceError):
        definition.value = 0

    nominal.magnitude[...] = 0
    assert getattr(constants, symbol).magnitude == number


def test_unknown_constant():
    with pytest.raises(KeyError):
        constants.info("g")
    with pytest.raises(AttributeError):
        _ = constants.g


def test_earlier_constant_record_defaults_to_unspecified_conventions():
    # Frozen records in 0.0.14 stored these seven fields in order.
    original = constants.info("omega")
    state = [
        original.description,
        original.source,
        original.edition,
        original.status,
        original.value,
        original.standard_uncertainty,
        original.unit,
    ]
    restored = ConstantInfo.__new__(ConstantInfo)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))

    assert restored == original
    assert ConstantCollection({"omega": restored})["omega"] == constants.omega


def test_constant_record_keeps_fractional_unit_powers():
    # A display string rounds 1/3 to six figures, changing the dimension.
    unit = u.m ** (1 / 3) / u.s
    original = ConstantInfo("Example", "Synthetic", "1", "estimated", 2.0, 0.1, unit)

    restored = pickle.loads(pickle.dumps(original))

    assert restored == original
    assert ConstantCollection({"x": restored})["x"].m_as(unit) == 2.0


def test_collections_keep_editions_and_units_separate():
    # Synthetic potential estimates with the same symbol in two editions.
    first = ConstantInfo(
        "Reference potential",
        "Example table",
        "1",
        "estimated",
        60.0,
        None,
        u.m**2 / u.s**2,
        scale="TCG",
        tide_system="zero-tide",
    )
    definitions = {"W": first}
    earlier = ConstantCollection(definitions)
    definitions["W"] = replace(
        first,
        edition="2",
        status="adopted",
        value=6.0,
        standard_uncertainty=0.0,
        unit=u.gpu,
        scale="TT",
        tide_system="tide-free",
    )
    later = ConstantCollection(definitions)

    assert list(earlier) == ["W"]
    assert len(later) == 1
    assert earlier.info("W") == first
    assert later.info("W") != earlier.info("W")
    assert later.info("W").edition == "2"
    assert earlier.info("W").standard_uncertainty is None
    assert later.info("W").standard_uncertainty == 0
    assert later.info("W").scale == "TT"
    assert later.info("W").tide_system == "tide-free"
    assert pickle.loads(pickle.dumps(later.info("W"))) == later.info("W")

    assert later["W"].units == u.gpu
    assert earlier["W"].units == u.m**2 / u.s**2
    assert later["W"].magnitude == 6
    assert earlier["W"].magnitude == 60

    with pytest.raises(KeyError):
        earlier.info("w")
    with pytest.raises(KeyError):
        _ = later["G"]
    with pytest.raises(TypeError):
        earlier["W"] = 0 * u.gpu


def test_collection_returns_fresh_quantities_with_explicit_angles():
    angle = ConstantInfo(
        "Initial angle", "Example", "1", "estimated", 0.25, 0.01, u.rev
    )
    ratio = replace(angle, description="Mass ratio", unit=u.dimensionless)
    values = ConstantCollection({"theta": angle, "q": ratio})

    values["theta"].magnitude[...] = 0

    assert magnitude_in(values["theta"], u.deg) == 90
    assert values.info("theta").standard_uncertainty == 0.01
    with pytest.raises(ValueError, match="angle"):
        magnitude_in(values["q"], u.deg)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"value": None}, TypeError),
        ({"value": float("inf")}, ValueError),
        ({"value": np.timedelta64(4, "ns")}, TypeError),
        ({"standard_uncertainty": -1}, ValueError),
        ({"standard_uncertainty": float("nan")}, ValueError),
        ({"standard_uncertainty": True}, TypeError),
        ({"standard_uncertainty": np.timedelta64(4, "ns")}, TypeError),
        ({"source": ""}, ValueError),
        ({"edition": " "}, ValueError),
        ({"scale": ""}, ValueError),
        ({"tide_system": " "}, ValueError),
    ],
)
def test_invalid_definition(change, error):
    definition = replace(constants.info("G"), **change)
    with pytest.raises(error):
        ConstantCollection({"G": definition})


def test_collection_rejects_foreign_units_and_invalid_entries():
    with pytest.raises(TypeError, match="registry"):
        ConstantCollection(
            {"c": replace(constants.info("c"), unit=pint.UnitRegistry().m)}
        )
    with pytest.raises(TypeError, match="ConstantInfo"):
        ConstantCollection({"G": constants.G})
    with pytest.raises(ValueError, match="symbol"):
        ConstantCollection({" ": constants.info("G")})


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
