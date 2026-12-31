"""Closed vocabulary for scientific records in the shared Pint registry."""

import math
from fractions import Fraction

from thegeodesy.metrology import u

# Only these local constants are resolved as names. In particular, ct and ph
# would resolve to carat and picohour. Neither identity belongs in this table.
_LEGACY = {
    u.get_name(name): u.Unit(name)
    for name in (
        "km m cm mm um nm ft s ms us ns minute hour day year Hz rad deg arcmin "
        "arcsec mas Gal mGal uGal nGal Eotvos mE uE gpu Pa hPa kPa mmHg K degC "
        "delta_degC percent ppm ppb kg g A mol cd count"
    ).split()
}
_UNITS = _LEGACY | {
    u.get_name(name): u.Unit(name)
    for name in (
        "bar mbar ubar dbar MPa GPa mPa uPa atm torr inHg "
        "permille strain microstrain nanostrain dm dam pm inch "
        "mHz kHz MHz mK degF delta_degF"
    ).split()
}
_FACTORS = {
    name: float(u.get_base_units(unit, system="mks")[0])
    for name, unit in _UNITS.items()
}
_OFFSETS = {
    u.get_name(name): float(u.Quantity(0.0, name).m_as(u.K))
    for name in ("degC", "degF")
}
_MAX_POWER = 32
_MAX_DENOMINATOR = 64


def _term(symbol, power):
    """Express a power without rounding it or losing an exact Fraction."""
    if symbol not in _UNITS:
        raise ValueError("Unknown exchange unit")
    if type(power) not in (int, float, Fraction) or not 0 < abs(power) <= _MAX_POWER:
        raise ValueError("Invalid unit power")

    ratio = Fraction(power).limit_denominator(_MAX_DENOMINATOR)
    if type(power) is float:
        if float(ratio) != power:
            raise ValueError("Inexact rational unit power")
    elif ratio != power:
        raise ValueError("Unrepresentable unit power")

    return dict(
        symbol=symbol,
        factor=_FACTORS[symbol],
        offset=_OFFSETS.get(symbol, 0.0),
        numerator=ratio.numerator,
        denominator=ratio.denominator,
        kind=type(power).__name__,
    )


def _power(term):
    n, d = term["numerator"], term["denominator"]
    if (
        type(n) is not int
        or type(d) is not int
        or not 1 <= d <= _MAX_DENOMINATOR
        or not 0 < abs(n) <= _MAX_POWER * d
        or math.gcd(n, d) != 1
    ):
        raise ValueError("Invalid rational unit power")
    if term["kind"] == "int" and d == 1:
        return n
    if term["kind"] == "float":
        return n / d
    if term["kind"] == "Fraction":
        return Fraction(n, d)
    raise ValueError("Invalid unit power type")


def _legacy_unit(unit):
    return all(
        name in _LEGACY and type(power) in (int, float)
        for name, power in unit._units.items()
    )


def unit_record(unit, *, other=None):
    """Keep legacy mappings and preserve factor order in new conversions."""
    tokens = dict(unit._units)
    # JSON sorts mapping keys. Reordering factors on either side of a
    # conversion can change Pint's last bit when replayed with a cold cache.
    legacy = _legacy_unit(unit)
    if legacy and (other is None or _legacy_unit(other)):
        restore_unit(tokens)
        return tokens

    record = [_term(name, power) for name, power in tokens.items()]
    if not record:
        return {}
    restore_unit(record)
    return tokens if legacy and list(tokens) == sorted(tokens) else record


def ordered_units(source, target):
    """Recover the order Pint used for a previously cached quotient."""
    quotient = source._units / target._units

    # Equal containers share an entry. Only consult the stored key on a
    # writer mismatch. The cached numerical result is never evidence.
    def reorder(unit, order):
        terms = dict(unit._units)
        ordered = {name: terms[name] for name in order if name in terms}
        return u.Unit(u.UnitsContainer(ordered | terms))

    for key in u._cache.root_units.copy():
        if key == quotient:
            return reorder(source, key), reorder(target, key)
    return source, target


def conversion_registry():
    """Share Pint definitions but isolate conversion and root factor lookups."""
    registry = object.__new__(type(u))
    registry.__dict__ = vars(u).copy()
    registry._cache = type(u._cache)()
    return registry


def restore_unit(record, *, extended=False):
    """Validate scale declarations before forming a unit from trusted objects."""
    if isinstance(record, dict):
        for name, power in record.items():
            if (
                name not in _LEGACY
                or type(power) not in (int, float)
                or not abs(power) <= _MAX_POWER
            ):
                raise ValueError("Invalid exchange unit")
        if extended and record:
            terms = [_term(name, record[name]) for name in sorted(record)]
            return restore_unit(terms)
        powers = record
    elif isinstance(record, list) and 0 < len(record) <= len(_UNITS):
        powers = {}
        scale = Fraction(0)
        for term in record:
            name = term["symbol"]
            power = _power(term)
            factor, offset = term["factor"], term["offset"]
            if (
                name in powers
                or type(factor) is not float
                or not 1e-15 <= factor <= 1e9
                or type(offset) is not float
                or not math.isfinite(offset)
                or term != _term(name, power)
            ):
                raise ValueError("Invalid unit definition")
            if name in _OFFSETS and (power != 1 or len(record) != 1):
                raise ValueError("Use a temperature difference in a unit product")

            # Count reciprocal scales too. Keep decimal prefix exponents
            # exact at the inclusive limit, independent of factor order.
            ratio = Fraction(term["numerator"], term["denominator"])
            scale += abs(ratio * Fraction(math.log10(factor)))
            if scale > 120:
                raise ValueError("Excessive unit scale")
            powers[name] = power
    else:
        raise ValueError("Invalid exchange unit")

    unit = u.dimensionless
    for name, power in powers.items():
        unit *= _UNITS[name] ** power
    return unit
