"""Numerical standards of the IERS Conventions (2010), working version 1.3.0.

Each symbol returns a fresh Pint quantity. Use :func:`info` to inspect
its source, units and uncertainty. The values of ``G`` and ``au`` belong
to this edition. The default constants remain independent.

Notes
-----
Table 1.1 [1]_ gives a TCG-compatible estimate of Earth's gravitational
parameter. Section 1.2 gives the rounded TT value of the same estimate.
Its uncertainty scales by the exact factor :math:`1-L_G`. For ``a``,
``ge`` and ``R0`` the table treats the difference between the two scales
as negligible at the quoted precision. These entries leave the scale unset.

The November 2017 revision of Table 1.1 reports the geoid potential
``W0`` for epoch 2010.0 with its formal error [2]_. It retains the
earlier tabulated scale factor ``R0``. Sánchez et al. recommend zero-tide
inputs for estimating the potential, which is theoretically independent
of tide system. The IHRS fixes the same numerical potential as its
reference and specifies mean tide for its data and parameters [3]_.
The symbol ``W0_IHRF`` identifies that convention separately so the formal
error applies only to ``W0``.

The degree-two potential Love numbers ``k2`` and ``k20`` refer to the
elastic and anelastic zonal models respectively. The nominal displacement
numbers ``h2`` and ``l2`` omit latitude and frequency corrections [1]_.

References
----------
.. [1] Petit, G. and Luzum, B. (eds.), IERS Conventions (2010), updated
   version 1.3.0. See `Chapter 1, Table 1.1 and section 1.2
   <https://iers-conventions.obspm.fr/conventions/content/chapter1/icc1.pdf#page=4>`_,
   `Table 6.3
   <https://iers-conventions.obspm.fr/conventions/content/chapter6/icc6.pdf#page=5>`_
   and `section 7.1.1
   <https://iers-conventions.obspm.fr/conventions/content/chapter7/icc7.pdf#page=6>`_.
.. [2] Sánchez, L. et al. (2016). A conventional value for the geoid
   reference potential, section 9 and equation (23).
   https://doi.org/10.1007/s00190-016-0913-x
.. [3] IAG (2015), Resolution No. 1. Definition and Realization of an
   International Height Reference System. https://office.iag-aig.org/doc/5d7b8fd9d31dc.pdf
"""

from thegeodesy.metrology import u

from .constants import ConstantCollection, ConstantInfo

_EDITION = "IERS Conventions (2010) v1.3.0"
_TABLE = "Table 1.1"
_EARTH_GM = "Table 1.1 [7] (Ries et al., 1992) and section 1.2"
_GROTEN = "Table 1.1 [8] (Groten, 2004)"
_GM_UNIT = u.m**3 / u.s**2
_LG = 6.969290134e-10
_GM_UNCERTAINTY = 8e5


def _entry(
    description,
    value,
    uncertainty,
    unit=u.dimensionless,
    *,
    status="estimated",
    source=_TABLE,
    scale=None,
    tide_system=None,
):
    return ConstantInfo(
        description,
        source,
        _EDITION,
        status,
        value,
        uncertainty,
        unit,
        scale=scale,
        tide_system=tide_system,
    )


_CONSTANTS = ConstantCollection(
    {
        "c": _entry(
            "Speed of light in vacuum", 299792458.0, 0, u.m / u.s, status="defining"
        ),
        "k": _entry(
            "Gaussian gravitational constant in astronomical units",
            1.720209895e-2,
            0,
            status="defining",
        ),
        "L_G": _entry("Rate difference 1 - d(TT)/d(TCG)", _LG, 0, status="defining"),
        "L_B": _entry(
            "Rate difference 1 - d(TDB)/d(TCB)", 1.550519768e-8, 0, status="defining"
        ),
        "TDB0": _entry(
            "TDB - TCB at JD 2443144.5 TAI", -6.55e-5, 0, u.s, status="defining"
        ),
        "theta0": _entry(
            "Earth rotation angle at J2000.0",
            0.7790572732640,
            0,
            u.rev,
            status="defining",
            scale="UT1",
        ),
        "dtheta_dt": _entry(
            "Rate of advance of Earth rotation angle per UT1 day",
            1.00273781191135448,
            0,
            u.rev / u.day,
            status="defining",
            scale="UT1",
        ),
        "G": _entry(
            "Newtonian constant of gravitation",
            6.67428e-11,
            6.7e-15,
            _GM_UNIT / u.kg,
            source="Table 1.1 [1] (Mohr et al., 2008)",
        ),
        "GM_sun": _entry(
            "Heliocentric gravitational parameter",
            1.32712442099e20,
            1e10,
            _GM_UNIT,
            status="derived",
            scale="TCB",
            source="Table 1.1 [5], scaled from Folkner et al. (2008)",
        ),
        "J2_sun": _entry(
            "Dynamical form factor of the Sun",
            2.0e-7,
            None,
            status="adopted",
            source="Table 1.1 [5] (DE421)",
        ),
        "mu": _entry(
            "Moon to Earth mass ratio",
            0.0123000371,
            4e-10,
            source="Table 1.1 [6] (Pitjeva and Standish, 2009)",
        ),
        "GM_earth_tcg": _entry(
            "Geocentric gravitational parameter",
            3.986004418e14,
            _GM_UNCERTAINTY,
            _GM_UNIT,
            source=_EARTH_GM,
            scale="TCG",
        ),
        "GM_earth_tt": _entry(
            "Geocentric gravitational parameter scaled from GM_earth_tcg",
            3.986004415e14,
            _GM_UNCERTAINTY * (1 - _LG),
            _GM_UNIT,
            status="derived",
            source=_EARTH_GM,
            scale="TT",
        ),
        "a": _entry(
            "Equatorial radius of the Earth",
            6378136.6,
            0.1,
            u.m,
            source=_GROTEN,
            tide_system="zero-tide",
        ),
        "J2_earth": _entry(
            "Dynamical form factor of the Earth",
            1.0826359e-3,
            1e-10,
            source=_GROTEN,
            tide_system="zero-tide",
        ),
        "rf": _entry(
            "Inverse flattening of the Earth",
            298.25642,
            1e-5,
            source=_GROTEN,
            tide_system="zero-tide",
        ),
        "ge": _entry(
            "Mean equatorial gravity",
            9.7803278,
            1e-6,
            u.m / u.s**2,
            source=_GROTEN,
            tide_system="zero-tide",
        ),
        "W0": _entry(
            "Estimated potential of the geoid at 2010.0",
            62636853.4,
            0.02,
            u.m**2 / u.s**2,
            source="Table 1.1 [10], 2017 update. Sánchez et al. (2016), "
            "https://doi.org/10.1007/s00190-016-0913-x",
        ),
        "W0_IHRF": ConstantInfo(
            "Conventional IHRS reference potential",
            "https://office.iag-aig.org/doc/5d7b8fd9d31dc.pdf#page=1",
            "IAG 2015 Resolution No. 1",
            "adopted",
            62636853.4,
            0,
            u.m**2 / u.s**2,
            tide_system="mean-tide",
        ),
        "R0": _entry(
            "Tabulated geopotential scale factor",
            6363672.6,
            0.1,
            u.m,
            status="derived",
            source=_GROTEN,
        ),
        "H": _entry(
            "Dynamical flattening",
            0.003273795,
            1e-9,
            source="Table 1.1 [9] (IAU 2006/2000 precession and nutation)",
        ),
        "eps0": _entry(
            "Obliquity of the ecliptic at J2000.0", 84381.406, 0.001, u.arcsec
        ),
        "au": _entry(
            "Astronomical unit",
            1.49597870700e11,
            3,
            u.m,
            source="Table 1.1 [6] (Pitjeva and Standish, 2009)",
            scale="TDB",
        ),
        "L_C": _entry(
            "Average rate difference 1 - d(TCG)/d(TCB)", 1.48082686741e-8, 2e-17
        ),
        "k2": _entry(
            "Elastic zonal potential Love number of degree two",
            0.29525,
            0,
            status="adopted",
            source="Table 6.3",
        ),
        "k20": _entry(
            "Real part of the anelastic zonal Love number of degree two",
            0.30190,
            0,
            status="adopted",
            source="Table 6.3",
        ),
        "h2": _entry(
            "Nominal radial Love number of degree two",
            0.6078,
            0,
            status="adopted",
            source="IERS section 7.1.1",
        ),
        "l2": _entry(
            "Nominal horizontal Shida number of degree two",
            0.0847,
            0,
            status="adopted",
            source="IERS section 7.1.1",
        ),
    }
)

DEGREE2_LOVE_NUMBERS = ConstantCollection(
    {key: _CONSTANTS.info(key + "2") for key in ("k", "l", "h")}
)

__all__ = ["info", "DEGREE2_LOVE_NUMBERS", *_CONSTANTS]


def info(name: str) -> ConstantInfo:
    """Return the definition of a numerical standard in this collection.

    Parameters
    ----------
    name : str
        Case-sensitive symbol. Use ``k2`` for the potential Love number.
        The symbol ``k`` alone denotes the Gaussian gravitational constant.

    Returns
    -------
    ConstantInfo
        Read-only definition with the uncertainty in the same unit as
        the value. An unreported uncertainty is None. Zero indicates
        a fixed numerical convention.

    Raises
    ------
    KeyError
        If the collection has no such symbol.

    Examples
    --------
    >>> from thegeodesy.conventions import iers2010
    >>> iers2010.info("GM_earth_tcg").scale
    'TCG'
    >>> iers2010.info("W0").standard_uncertainty
    0.02
    >>> iers2010.info("W0_IHRF").status
    'adopted'
    """
    return _CONSTANTS.info(name)


def __getattr__(name):
    try:
        return _CONSTANTS[name]
    except KeyError:
        raise AttributeError(name) from None


def __dir__():
    return sorted(set(globals()) | set(__all__))
