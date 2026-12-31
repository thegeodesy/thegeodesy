"""Synthetic checks of unit identities, scales and powers in scientific records."""

import json
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from uuid import UUID

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from thegeodesy import u
from thegeodesy.data.records import (
    load_record,
    restore_record,
    save_record,
    scientific_record,
)
from thegeodesy.metrology import Quantity, Source, SourceRegistry

# A few binary64 rounding steps for prefix conversions and fractional powers.
RTOL = 8 * np.finfo(float).eps


@pytest.mark.parametrize(
    ("original", "display", "scale"),
    [
        (u.mbar, u.hPa, 1),
        (u.bar, u.mbar, 1000),
        (u.uGal / u.mbar, u.uGal / u.Pa, 0.01),
        (u.bar**-1, u.mbar**-1, 0.001),
        (u.mbar / u.bar, u.ppm, 1000),
        (u.permille, u.dimensionless, 0.001),
        (u.mbar**0.5, u.Pa**0.5, 10),
        (u.MPa ** (1 / 3), u.Pa ** (1 / 3), 100),
        (u.MPa ** Fraction(-1, 3), u.Pa ** Fraction(-1, 3), 0.01),
        (u.m ** Fraction(2, 3), u.mm ** Fraction(2, 3), 100),
    ],
)
def test_scaled_units_and_signed_sensitivity(tmp_path, original, display, scale):
    # One bar is 10^5 Pa. Prefixes apply before the signed exponent.
    source = Source("calibration", True)
    q = Quantity.from_responses(2.5 * original, {source: [[-0.25]]})
    converted = q.to(display)
    record = scientific_record(converted)

    path = tmp_path / "measurement"
    save_record(path, converted)
    assert json.loads(path.read_bytes()) == record
    sources = SourceRegistry()
    replay = load_record(path, sources=sources)
    save_record(tmp_path / "original", q)
    first = load_record(tmp_path / "original", sources=sources)
    assert (replay.to(original) - first).uncertainty.std.magnitude == 0

    assert replay.original_unit == original
    assert replay.nominal.units == display
    assert replay.to(original).nominal.magnitude == 2.5
    assert replay.to(original).responses[source][0, 0] == -0.25
    assert_allclose(replay.nominal.magnitude, 2.5 * scale, rtol=RTOL, atol=0)
    assert_allclose(replay.responses[source][0, 0], -0.25 * scale, rtol=RTOL, atol=0)
    assert_allclose(replay.uncertainty.std.magnitude, 0.25 * scale, rtol=RTOL, atol=0)
    assert scientific_record(replay) == record


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_conversion_replays_in_a_fresh_interpreter(tmp_path, reverse):
    # Sorting the display factors puts hPa before ms. Pint can then round
    # the conversion differently unless a previous call cached the slope.
    original, display = u.uGal / u.mbar, u.cm / u.ms**2 / u.hPa
    if reverse:
        original, display = display, original
    source = Source("bias", True, UUID(int=5))
    q = Quantity.from_responses(u.Quantity(1.0, original), {source: [[-1.0]]})
    converted = q.to(display)
    save_record(tmp_path / "original", q)
    save_record(tmp_path / "converted", converted)

    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from thegeodesy.data.records import load_record, save_record
from thegeodesy.metrology import SourceRegistry

sources = SourceRegistry()
value = load_record("converted", sources=sources)
original = load_record("original", sources=sources)
assert value.original_unit == original.nominal.units
assert (value.to(value.original_unit) - original).uncertainty.std.magnitude == 0
save_record("copy", value)
""",
        ],
        cwd=tmp_path,
        check=True,
    )

    assert (tmp_path / "copy").read_bytes() == (tmp_path / "converted").read_bytes()
    replay = load_record(tmp_path / "copy")
    assert replay.nominal.units == display
    assert replay.nominal.magnitude == converted.nominal.magnitude
    assert replay.responses[source][0, 0] == converted.responses[source][0, 0]
    # One Gal is one cm/s², one mbar is one hPa and one s is 1000 ms.
    scale = 1e12 if reverse else 1e-12
    assert_allclose(replay.nominal.magnitude, scale, rtol=RTOL, atol=0)
    assert_allclose(replay.responses[source][0, 0], -scale, rtol=RTOL, atol=0)

    record = scientific_record(replay)
    response = record["data"][1]["effects"][0]["data"]
    response[0] = float(np.nextafter(response[0], 0))
    del record["sha256"]
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = sha256(raw.encode()).hexdigest()
    with pytest.raises(ValueError, match="Inconsistent conversion origin"):
        restore_record(record)


@pytest.mark.parametrize(
    ("original", "display", "start", "end", "response"),
    [(u.degC, u.degF, 20, 68, -0.9), (u.degF, u.degC, 68, 20, -0.5)],
)
def test_temperature_offset_only_moves_the_estimate(
    original, display, start, end, response
):
    # F = 32 + 9 C / 5. Subtraction of the kelvin origin can lose a few ulps
    # on the scale of 300 K, including the final conversion to Fahrenheit.
    source = Source("correction", True)
    slope = -0.5 if original == u.degC else -0.9
    q = Quantity.from_responses(u.Quantity(float(start), original), {source: [[slope]]})
    record = scientific_record(q.to(display))
    replay = restore_record(json.loads(json.dumps(record)))

    assert replay.original_unit == original and replay.nominal.units == display
    assert replay.to(original).nominal.magnitude == start
    assert replay.to(original).responses[source][0, 0] == slope
    assert_allclose(replay.nominal.magnitude, end, rtol=0, atol=2e-13)
    assert_allclose(replay.responses[source][0, 0], response, rtol=RTOL, atol=0)
    delta = u.delta_degC if display == u.degC else u.delta_degF
    assert replay.uncertainty.std.units == delta
    assert_allclose(replay.uncertainty.std.magnitude, abs(response), rtol=RTOL, atol=0)


def test_large_integer_origin_is_not_normalised_to_a_base_unit():
    raw = np.array([2**64 - 1, 1], dtype=np.uint64)
    original = Quantity.from_responses(u.Quantity(raw, u.mbar), {})
    record = scientific_record(original.to(u.Pa))
    restored = restore_record(json.loads(json.dumps(record)))

    assert_array_equal(restored.to(u.mbar).nominal.magnitude, raw, strict=True)


def test_metre_to_millimetre_control():
    # Apply 1000 independently to both the level and its signed derivative.
    source = Source("bias", True)
    q = Quantity.from_responses(-1.25 * u.m, {source: [[-0.125]]})
    replay = restore_record(scientific_record(q.to(u.mm)))

    assert replay.nominal.magnitude == -1250
    assert replay.responses[source][0, 0] == -125
    assert replay.uncertainty.std == 125 * u.mm


@pytest.mark.parametrize("name", ["ct", "ph", "carat", "picohour", "furlong"])
def test_only_explicit_unit_identities(name):
    with pytest.raises(ValueError, match="unit"):
        scientific_record(Quantity.exact(1 * u.Unit(name)))


def test_count_identity():
    counted = restore_record(scientific_record(Quantity.exact(3 * u.count)))
    assert counted.nominal.units == u.count


def test_rational_and_scale_limits():
    for unit in (u.mbar**-32, u.mbar ** Fraction(1, 64), u.MPa**20):
        q = Quantity.exact(1 * unit)
        assert restore_record(scientific_record(q)).nominal.units == unit

    with pytest.raises(ValueError, match="scale"):
        scientific_record(Quantity.exact(1 * u.MPa**21))


def test_scale_limit_is_inclusive_in_any_order():
    # 6 * 93/5 + 9 * 3/5 + 3 = 6 * (1/5 + 99/5) = 120 decades.
    a, b, c = u.MPa ** Fraction(93, 5), u.GPa ** Fraction(3, 5), u.kPa
    assert a * b * c == b * c * a
    for unit in (
        b * c * a,
        a * b * c,
        u.MPa ** Fraction(1, 5) * u.MHz ** Fraction(99, 5),
        u.MPa**0.2 / u.MHz**19.8,
    ):
        q = Quantity.exact(u.Quantity(1.0, unit))
        assert restore_record(scientific_record(q)).nominal.units == unit

    # Even a reciprocal term increases the bound on intermediate scales.
    with pytest.raises(ValueError, match="scale"):
        scientific_record(Quantity.exact(1 * a * b * c / u.kHz ** Fraction(1, 64)))


def test_extended_temperature_products_still_require_differences():
    with pytest.raises(ValueError, match="temperature difference"):
        scientific_record(Quantity.exact(u.Quantity(3.0, u.degF * u.count)))


@pytest.mark.parametrize("power", [33, -33, Fraction(1, 65), np.pi])
def test_reject_unrepresentable_powers_without_rounding(power):
    with pytest.raises(ValueError, match="power"):
        scientific_record(Quantity.exact(1 * u.mbar**power))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("factor", 0),
        ("factor", -1),
        ("factor", True),
        ("factor", 1e200),
        ("factor", 1e-200),
        ("factor", 101.0),
        ("offset", 1.0),
        ("denominator", 0),
        ("denominator", -2),
        ("denominator", 65),
        ("denominator", True),
        ("numerator", 65),
        ("numerator", -65),
        ("numerator", 1.0),
        ("numerator", 2),
        ("kind", "int"),
        ("symbol", "ct"),
        ("symbol", "ph"),
        ("symbol", "carat"),
        ("symbol", "picohour"),
        ("symbol", "unknown"),
        ("symbol", "meter / second"),
    ],
)
def test_bad_unit_rolls_back_earlier_sources(field, bad, monkeypatch):
    old = Source("retained", True)
    new = Source("pending", True)
    registry = SourceRegistry()

    def reading(source):
        return Quantity.from_responses(2 * u.mbar, {source: [[1]]})

    restore_record(scientific_record(reading(old)), sources=registry)
    q = Quantity(2 * u.mbar ** Fraction(1, 2), uncertainty=0.25)
    record = scientific_record([reading(new), q.to(u.Pa ** Fraction(1, 2))])
    unit = record["data"][1][1][1]["origin"]["unit"]
    assert unit[0]["factor"] == 100
    assert unit[0]["numerator"] == 1 and unit[0]["denominator"] == 2
    unit[0][field] = bad
    del record["sha256"]
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = sha256(raw.encode()).hexdigest()

    def refuse_expression(*args, **kwargs):
        pytest.fail("Evaluated a unit expression during restoration")

    monkeypatch.setattr(u, "parse_expression", refuse_expression)
    with pytest.raises(ValueError, match=r"unit|power"):
        restore_record(record, sources=registry)

    # A failed transaction must neither reserve a new key nor lose the old one.
    revised = reading(Source("revised", True, new.key))
    restore_record(scientific_record(revised), sources=registry)
    changed = reading(Source("changed", True, old.key))
    with pytest.raises(ValueError, match="Conflicting"):
        restore_record(scientific_record(changed), sources=registry)


@pytest.mark.parametrize("reverse", [False, True])
def test_unordered_mapping_in_extended_conversion(reverse):
    original, display = u.mbar / u.s, u.Pa / u.s
    if reverse:
        original, display = display, original
    source = Source("bias", True, UUID(int=5))
    q = Quantity.from_responses(u.Quantity(2.0, original), {source: [[-0.5]]})
    record = scientific_record(q.to(display))
    state = record["data"][1]
    mapping = state["origin"] if reverse else state
    mapping["unit"] = dict(reversed(mapping["unit"].items()))
    restored = restore_record(json.loads(json.dumps(record)))
    assert restored.nominal.magnitude == (0.02 if reverse else 200)
    assert restored.responses[source][0, 0] == (-0.005 if reverse else -50)
    assert (restored.to(original) - q).uncertainty.std.magnitude == 0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("power", [1 / 65, 14, 1 / 64, 13])
def test_mixed_unit_bounds_apply_in_both_orders(reverse, power):
    a = u.m ** (-power) * u.nm**power * u.Pa
    b = u.Pa * u.nm**power / u.m**power
    assert a == b
    for unit in (a, b):
        original, display = (unit, u.mbar) if reverse else (u.mbar, unit)
        q = Quantity.exact(u.Quantity(1.0, original)).to(display)
        if power in (1 / 65, 14):
            with pytest.raises(ValueError, match=r"power|scale"):
                scientific_record(q)
        else:
            assert restore_record(scientific_record(q)).nominal == q.nominal


def test_cached_factor_order_is_portable(tmp_path):
    # Separate writers must not prime one another's quotient or slope caches.
    writer = """
import sys
from uuid import UUID
from thegeodesy import u
from thegeodesy.data.records import save_record
from thegeodesy.metrology import Quantity, Source

source = Source("bias", True, UUID(int=5))
q = Quantity.from_responses(u.Quantity(1., u.uGal/u.mbar), {source: [[-1.]]})
a, b = u.cm/u.hPa/u.ms**2, u.cm/u.ms**2/u.hPa
if sys.argv[1] == "a":
    save_record("a", q.to(a))
    save_record("warm", q.to(b))
else:
    save_record("b", q.to(b))
    save_record("zero", q.with_nominal(0.*q.original_unit).to(b))
"""
    reader = """
import json
import sys
from thegeodesy.data.records import load_record, scientific_record
from thegeodesy.metrology import SourceRegistry

registry = SourceRegistry()
for path in sys.argv[1:]:
    value = load_record(path, sources=registry)
    with open(path) as stream:
        assert scientific_record(value) == json.load(stream)
    original = value.to(value.original_unit)
    if path == "warm":
        reference = original
    assert (original - reference).uncertainty.std.magnitude == 0
"""
    for code, paths in [(writer, "a"), (writer, "b"), (reader, "ab"), (reader, "ba")]:
        args = ["warm", *paths] if code == reader else [paths]
        subprocess.run(
            [sys.executable, "-B", "-c", code, *args], cwd=tmp_path, check=True
        )

    # A zero estimate cannot distinguish the slopes. The ordered factors must.
    prime = load_record(tmp_path / "a")
    prime.to(prime.nominal.units)
    record = json.loads((tmp_path / "zero").read_bytes())
    response = record["data"][1]["effects"][0]["data"]
    assert response == [-1.0000000000000002e-12]
    response[0] = -1e-12
    del record["sha256"]
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = sha256(raw.encode()).hexdigest()
    registry = SourceRegistry()
    with pytest.raises(ValueError, match="Inconsistent conversion origin"):
        restore_record(record, sources=registry)
    revised = Source("revised", True, UUID(int=5))
    q = Quantity.from_responses(1.0 * u.mbar, {revised: [[1.0]]})
    restore_record(scientific_record(q), sources=registry)


@pytest.mark.parametrize("field", ["nominal", "sign", "width"])
def test_forged_product_origin_rolls_back(field):
    source = Source("bias", True)
    q = Quantity.from_responses(2.0 * u.mbar / u.s, {source: [[-0.5]]})
    record = scientific_record(q.to(u.Pa / u.s))
    origin = record["data"][1]["origin"]
    if field == "nominal":
        origin["magnitude"] = 3.0
    elif field == "sign":
        origin["effects"][0]["data"][0] *= -1
    else:
        origin["effects"][0]["width"] += 1
    del record["sha256"]
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["sha256"] = sha256(raw.encode()).hexdigest()
    registry = SourceRegistry()
    with pytest.raises(ValueError):
        restore_record(record, sources=registry)
    revised = Source("revised", True, source.key)
    replacement = Quantity.from_responses(1.0 * u.mbar, {revised: [[1.0]]})
    restore_record(scientific_record(replacement), sources=registry)
