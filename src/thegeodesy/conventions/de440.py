"""Gravitational parameters from the JPL DE440 and DE441 ephemerides.

Each ``GM_*`` lookup returns a fresh Pint quantity in km³/s². The suffix
``_system`` includes the satellites of the named body. Earth and the Moon
have separate entries. Use :func:`info` to inspect the source of each value.

Notes
-----
The values follow Park et al. (2021, Table 2) [1]_. The ephemerides use
barycentric dynamical time (TDB, section 2.3). Converting :math:`GM` to m³/s²
multiplies its numerical value by :math:`1000^3` and preserves TDB compatibility.

For Ceres and Vesta, the JPL kernel ``gm_de440.tpc`` [2]_ uses a separate
small-body data set (SB441-N16). Its values differ from those in Table 2.

References
----------
.. [1] Park, R. S., Folkner, W. M., Williams, J. G. and Boggs, D. H. (2021).
   The JPL Planetary and Lunar Ephemerides DE440 and DE441.
   The Astronomical Journal, 161, 105. https://doi.org/10.3847/1538-3881/abd414
.. [2] JPL NAIF (2022). Mass parameters for planets, natural satellites, and
   other major objects. See source 3 and entries BODY2000001 and BODY2000004.
   https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/gm_de440.tpc

Examples
--------
>>> from thegeodesy import u
>>> from thegeodesy.conventions import de440
>>> float(de440.GM_earth.m_as(u.m**3 / u.s**2))
398600435507000.0
"""

from thegeodesy.metrology import u

from .constants import ConstantCollection, ConstantInfo

_TABLE = "Park et al. (2021), Table 2 (https://doi.org/10.3847/1538-3881/abd414)"
_SSD_JPL = "SSD JPL 2020, JPL Solar System Dynamics (https://ssd.jpl.nasa.gov)"


def _parameter(
    body: str, value: float, *, adopted_from: str | None = None
) -> ConstantInfo:
    origin = "Estimated from DE440" if adopted_from is None else adopted_from
    return ConstantInfo(
        description=f"Gravitational parameter of {body}",
        source=f"{_TABLE}. {origin}",
        edition="DE440 and DE441",
        status="estimated" if adopted_from is None else "adopted",
        value=value,
        standard_uncertainty=None,
        unit=u.km**3 / u.s**2,
        scale="TDB",
    )


_PARAMETERS = ConstantCollection(
    {
        "GM_sun": _parameter("the Sun", 132712440041.279419),
        "GM_mercury": _parameter(
            "Mercury",
            22031.868551,
            adopted_from=(
                "Konopliv et al. (2020), https://doi.org/10.1016/j.icarus.2019.07.020"
            ),
        ),
        "GM_venus": _parameter(
            "Venus",
            324858.592000,
            adopted_from=(
                "Konopliv et al. (1999), https://doi.org/10.1006/icar.1999.6086"
            ),
        ),
        "GM_earth": _parameter("Earth", 398600.435507),
        "GM_mars_system": _parameter(
            "the Mars system",
            42828.375816,
            adopted_from=(
                "Konopliv et al. (2016), https://doi.org/10.1016/j.icarus.2016.02.052"
            ),
        ),
        "GM_jupiter_system": _parameter(
            "the Jupiter system", 126712764.100000, adopted_from=_SSD_JPL
        ),
        "GM_saturn_system": _parameter(
            "the Saturn system", 37940584.841800, adopted_from=_SSD_JPL
        ),
        "GM_uranus_system": _parameter(
            "the Uranus system",
            5794556.400000,
            adopted_from=(
                "Jacobson (2014), https://doi.org/10.1088/0004-6256/148/5/76"
            ),
        ),
        "GM_neptune_system": _parameter(
            "the Neptune system",
            6836527.100580,
            adopted_from=(
                "Jacobson (2009), https://doi.org/10.1088/0004-6256/137/5/4322"
            ),
        ),
        "GM_pluto_system": _parameter(
            "the Pluto system",
            975.500000,
            adopted_from=(
                "Brozović et al. (2015), https://doi.org/10.1016/j.icarus.2014.03.015"
            ),
        ),
        "GM_moon": _parameter("the Moon", 4902.800118),
        "GM_ceres": _parameter(
            "Ceres",
            62.62890,
            adopted_from=(
                "Park et al. (2016), https://doi.org/10.1038/nature18955. "
                "Konopliv et al. (2018), https://doi.org/10.1016/j.icarus.2017.08.005. "
                "Park et al. (2019), https://doi.org/10.1016/j.icarus.2018.10.024. "
                "Park et al. (2020a), https://doi.org/10.1038/s41550-020-1019-1"
            ),
        ),
        "GM_vesta": _parameter(
            "Vesta",
            17.288245,
            adopted_from=(
                "Konopliv et al. (2014), https://doi.org/10.1016/j.icarus.2013.09.005. "
                "Park et al. (2014), https://doi.org/10.1016/j.icarus.2013.12.005"
            ),
        ),
    }
)

__all__ = ["info", *_PARAMETERS]


def info(name: str) -> ConstantInfo:
    """Return the definition of a DE440 gravitational parameter.

    Parameters
    ----------
    name : str
        Case-sensitive symbol, such as ``GM_earth`` or ``GM_mars_system``.

    Returns
    -------
    ConstantInfo
        Read-only definition in km³/s². The Sun, Earth and Moon have status
        ``estimated`` from the DE440 fit. The remaining values have status
        ``adopted``. Table 2 reports no standard uncertainties, so
        ``standard_uncertainty`` is ``None``.

    Raises
    ------
    KeyError
        If the symbol is absent from this collection.

    Examples
    --------
    >>> from thegeodesy.conventions import de440
    >>> de440.info("GM_mars_system").description
    'Gravitational parameter of the Mars system'
    >>> de440.info("GM_earth").scale
    'TDB'
    """
    return _PARAMETERS.info(name)


def __getattr__(name):
    try:
        return _PARAMETERS[name]
    except KeyError:
        raise AttributeError(name) from None


def __dir__():
    return sorted(set(globals()) | set(__all__))
