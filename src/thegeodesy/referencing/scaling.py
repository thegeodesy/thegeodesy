"""Coordinate scale changes for declared physical parameters."""

import numpy as np

from thegeodesy.conventions import iers2010
from thegeodesy.metrology import Quantity, u

__all__ = ["tcg_to_tt_gm"]


def tcg_to_tt_gm(gm):
    r"""Scale a TCG-compatible gravitational parameter to TT compatibility.

    Parameters
    ----------
    gm : pint.Quantity or thegeodesy.metrology.Quantity
        Positive, finite scalar or non-empty vector of TCG-compatible
        gravitational parameters in m³/s² or equivalent units. Supply
        integer or floating-point magnitudes. The caller declares the
        input scale. Physical units alone cannot specify it.

    Returns
    -------
    pint.Quantity or thegeodesy.metrology.Quantity
        Unrounded TT-compatible values in the input units and shape.
        Measurements retain the original uncertainty sources.

    Raises
    ------
    TypeError
        If the input lacks units from the shared registry.
    ValueError
        If the units, magnitudes or shape are invalid.

    Notes
    -----
    The IERS relation [1]_ is
    :math:`GM_{\mathrm{TT}}=(1-L_G)GM_{\mathrm{TCG}}`.
    The defining rate factor also multiplies each signed response to a
    source of uncertainty. The IERS example rounds the scaled Earth value
    to the nearest :math:`10^5\,\mathrm{m^3\,s^{-2}}`. An epoch conversion
    requires a separate time transformation.

    References
    ----------
    .. [1] IERS Conventions (2010), section 1.2, Table 1.1 and the TT example.
       https://iers-conventions.obspm.fr/conventions/content/chapter1/icc1.pdf#page=5

    Examples
    --------
    >>> from thegeodesy.conventions import iers2010
    >>> from thegeodesy.referencing.scaling import tcg_to_tt_gm
    >>> tt = tcg_to_tt_gm(iers2010.GM_earth_tcg)
    >>> round(float(tt.magnitude))
    398600441522204
    """
    plain = isinstance(gm, u.Quantity)
    if plain:
        if np.asarray(gm.magnitude).dtype.kind not in "iuf":
            raise ValueError("Supply real numerical GM values")
        gm = Quantity.exact(gm)
    if not isinstance(gm, Quantity):
        raise TypeError("Supply a TCG-compatible GM with physical units")

    nominal = gm.nominal
    # Pint treats angles as dimensionless. A derivative per radian
    # has the same dimensionality as GM but retains the angular unit.
    if nominal.to_base_units().units != u.m**3 / u.s**2:
        raise ValueError(
            "Expected a gravitational parameter in volume per time squared"
        )
    if np.any(nominal.magnitude <= 0):
        raise ValueError("Supply positive gravitational parameters")

    tt = gm * (1 - iers2010.info("L_G").value)
    return tt.nominal if plain else tt
