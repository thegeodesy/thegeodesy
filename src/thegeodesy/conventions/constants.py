"""Named physical constants in the shared registry.

Each lookup returns an ordinary Pint quantity. Use :func:`info` to inspect
the specific adopted edition before using a value in a calculation.
Reported uncertainty is metadata and does not imply independence when
the same constant occurs in several measurements.
"""

from dataclasses import dataclass

from thegeodesy.metrology import u


@dataclass(frozen=True, slots=True)
class ConstantInfo:
    """Definition of one constant in one edition.

    Attributes
    ----------
    description, source, edition : str
        Physical meaning, reference URL and adopted publication or system.
    status : str
        Defining, adopted by convention or estimated from observations.
    value, standard_uncertainty : float
        Nominal magnitude and standard uncertainty in the stated unit.
        Zero denotes an exact defining or adopted numerical value. It does
        not describe the accuracy of a particular physical realization.
    unit : pint.Unit
        Common unit for both magnitudes.
    """

    description: str
    source: str
    edition: str
    status: str
    value: float
    standard_uncertainty: float
    unit: u.Unit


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

__all__ = ["ConstantInfo", "info", *_DEFINITIONS]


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
    return _DEFINITIONS[name]


def __getattr__(name):
    if name not in _DEFINITIONS:
        raise AttributeError(name)
    definition = info(name)
    return u.Quantity(definition.value, definition.unit)


def __dir__():
    return sorted(set(globals()) | set(__all__))
