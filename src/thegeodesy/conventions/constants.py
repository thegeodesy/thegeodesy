"""Named physical constants in the shared registry.

Each lookup returns an ordinary Pint quantity. Use :func:`info` to inspect
the specific adopted edition before using a value in a calculation.
Reported uncertainty is metadata and does not imply independence when
the same constant occurs in several measurements.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from math import isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np
from pint.util import to_units_container

from thegeodesy.metrology import u


@dataclass(frozen=True, slots=True)
class ConstantInfo:
    """Definition of one constant in one edition.

    Parameters
    ----------
    description, source, edition : str
        Physical meaning, source reference and adopted publication or system.
    status : str
        Whether the value is defining, adopted, estimated or derived.
    value : float
        Nominal magnitude in the stated unit.
    standard_uncertainty : float or None
        Standard uncertainty in the same unit. Use None if unreported.
        Zero denotes an exact numerical value and says nothing about
        the accuracy of a physical realisation.
    unit : pint.Unit
        Unit from the shared registry. Use explicit units for angles.
    scale : str, optional
        Compatibility scale of the value, for example 'TCG' or 'TT'.
        Omit if unspecified or inapplicable. No scaling is applied.
    tide_system : str, optional
        Permanent tide convention as declared by the source. Omit if
        unspecified or inapplicable. No tide correction is applied.
    """

    description: str
    source: str
    edition: str
    status: str
    value: float
    standard_uncertainty: float | None
    unit: u.Unit
    scale: str | None = field(default=None, kw_only=True)
    tide_system: str | None = field(default=None, kw_only=True)

    def __getstate__(self):
        # The application's Pint registry may lack our geodetic units.
        # Preserve the exact powers, including fractions, independently
        # of the registry and its display precision.
        return [
            to_units_container(self.unit)
            if entry.name == "unit"
            else getattr(self, entry.name)
            for entry in fields(self)
        ]

    def __setstate__(self, state):
        # Earlier slotted records ended at unit. Pint restores that unit
        # in its application registry, which may differ from ours.
        if len(state) == 7:
            state = (*state, None, None)
        for entry, value in zip(fields(self), state, strict=True):
            if entry.name == "unit":
                value = u.Unit(value)
            object.__setattr__(self, entry.name, value)


class ConstantCollection(Mapping[str, u.Quantity]):
    """Look up nominal quantities and their definitions by symbol.

    Parameters
    ----------
    definitions : mapping of str to ConstantInfo
        Case-sensitive symbols without surrounding whitespace and their
        definitions. The collection takes a read-only snapshot, independent
        of the module defaults. Each lookup by symbol returns a fresh
        quantity in the stated unit.

    Raises
    ------
    TypeError
        For an invalid definition, magnitude or unit registry.
    ValueError
        For an invalid symbol, a blank metadata field, a non-finite magnitude
        or a negative standard uncertainty.

    Notes
    -----
    Mapping equality compares nominal quantities. Compare the records
    returned by ``info(name)`` to check editions, uncertainties and conventions.

    Examples
    --------
    Inspect a synthetic angular definition with no reported uncertainty.

    >>> from thegeodesy import u
    >>> from thegeodesy.conventions.constants import ConstantCollection, ConstantInfo
    >>> angle = ConstantInfo("Initial angle", "Example", "1", "estimated",
    ...                      0.25, None, u.rev, scale="UT1")
    >>> angles = ConstantCollection({"theta": angle})
    >>> float(angles["theta"].m_as(u.deg))
    90.0
    >>> angles.info("theta").standard_uncertainty is None
    True
    """

    def __init__(self, definitions: Mapping[str, ConstantInfo]):
        if not isinstance(definitions, Mapping):
            raise TypeError("Supply a mapping of symbols to definitions")
        entries = dict(definitions)
        for name, definition in entries.items():
            _check_definition(name, definition)
        self._definitions = MappingProxyType(entries)

    def info(self, name: str) -> ConstantInfo:
        """Return the read-only definition for a case-sensitive symbol.

        Parameters
        ----------
        name : str
            Symbol in this collection.

        Returns
        -------
        ConstantInfo
            The published value, unit, uncertainty and conventions.

        Raises
        ------
        KeyError
            If the symbol is absent from this collection.
        """
        return self._definitions[name]

    def __getitem__(self, name: str) -> u.Quantity:
        definition = self.info(name)
        return u.Quantity(definition.value, definition.unit)

    def __iter__(self) -> Iterator[str]:
        return iter(self._definitions)

    def __len__(self) -> int:
        return len(self._definitions)


def _check_magnitude(value, label):
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, Real):
        raise TypeError(f"Supply a real scalar for {label}")
    if not isfinite(value):
        raise ValueError(f"Supply a finite {label}")


def _check_definition(name, definition):
    if not isinstance(definition, ConstantInfo):
        raise TypeError("Supply a ConstantInfo for each symbol")
    if not isinstance(definition.unit, u.Unit):
        raise TypeError("Use a unit from the shared registry")

    if not isinstance(name, str) or not name.strip() or name.strip() != name:
        raise ValueError("Supply a non-blank symbol without surrounding whitespace")
    for label in ("description", "source", "edition", "status", "scale", "tide_system"):
        value = getattr(definition, label)
        if label in ("scale", "tide_system") and value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Supply a non-blank {label} for {name}")

    _check_magnitude(definition.value, f"value for {name}")
    uncertainty = definition.standard_uncertainty
    if uncertainty is not None:
        _check_magnitude(uncertainty, f"standard uncertainty for {name}")
        if uncertainty < 0:
            raise ValueError(f"Standard uncertainty for {name} must be non-negative")


_DEFINITIONS = {
    "c": ConstantInfo(
        "Speed of light in vacuum",
        "https://www.bipm.org/en/si-base-units/metre",
        "SI Brochure, 9th edition (2019)",
        "defining",
        299792458.0,
        0.0,
        u.m / u.s,
    ),
    "G": ConstantInfo(
        "Newtonian constant of gravitation",
        "https://physics.nist.gov/cuu/pdf/wall_2022.pdf",
        "CODATA 2022",
        "estimated",
        6.67430e-11,
        1.5e-15,
        u.m**3 / (u.kg * u.s**2),
    ),
    "g0": ConstantInfo(
        "Standard acceleration of gravity",
        "https://physics.nist.gov/cgi-bin/cuu/Value?gn=",
        "CODATA 2022",
        "adopted",
        9.80665,
        0.0,
        u.m / u.s**2,
    ),
    "omega": ConstantInfo(
        "Nominal mean angular velocity of the Earth",
        "https://earth-info.nga.mil/?action=wgs84&dir=wgs84",
        "WGS 84 defining parameters",
        "adopted",
        7.292115e-5,
        0.0,
        u.rad / u.s,
    ),
}

_DEFAULTS = ConstantCollection(_DEFINITIONS)

__all__ = ["ConstantCollection", "ConstantInfo", "info", *_DEFAULTS]


def info(name: str) -> ConstantInfo:
    """Look up the scientific definition behind a nominal constant.

    Parameters
    ----------
    name : {'c', 'G', 'g0', 'omega'}
        Case-sensitive symbol. The nominal angular rate is a convention.
        Use Earth orientation observations for time-dependent rotation.

    Returns
    -------
    ConstantInfo
        Read-only metadata including standard uncertainty in the same
        unit as the corresponding quantity.

    Raises
    ------
    KeyError
        If the symbol is absent from this collection.

    Examples
    --------
    >>> from thegeodesy.conventions import constants
    >>> constants.info("G").edition
    'CODATA 2022'
    >>> float(constants.g0.magnitude)
    9.80665
    """
    return _DEFAULTS.info(name)


def __getattr__(name):
    try:
        return _DEFAULTS[name]
    except KeyError:
        raise AttributeError(name) from None


def __dir__():
    return sorted(set(globals()) | set(__all__))
