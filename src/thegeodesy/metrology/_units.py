"""Physical units at the boundary between measurements and numerical models."""

import pint

# Keep scalar magnitudes array-like so the same code can inspect their
# shape and dtype as for vectors. Leave Pint's application registry alone.
u = pint.UnitRegistry(force_ndarray_like=True)
u.define("Eotvos = 1e-9 / second ** 2 = E")
u.define("geopotential_unit = kGal * meter = gpu")
u.define("parts_per_billion = 1e-9 = ppb")
u.define("@alias turn = rev")


def magnitude_in(value, unit):
    """Convert a physical input to the numerical unit expected by a model.

    Parameters
    ----------
    value : pint.Quantity
        Scalar or array from the shared registry. A plane angle requires
        angular units, even though Pint treats radians as dimensionless.
    unit : pint.Unit
        Required unit from the same registry. Use an explicit unit object
        so that the caller controls the interpretation of input labels.

    Returns
    -------
    scalar or array_like
        Magnitude in the required unit with the input shape. Converting
        to the original unit may return a view of the original data.

    Raises
    ------
    TypeError
        If an input lacks physical units or belongs to another registry.
    ValueError
        If the dimensions are incompatible or an angle is expected but
        the input is a ratio, count or another nonangular quantity.

    Notes
    -----
    Convert absolute temperatures as points on a scale. Supply temperature
    differences in delta units when converting increments or sensitivities.
    Range, reference direction and wrapping belong to the calling model.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import magnitude_in
    >>> round(float(magnitude_in(-308 * u.uGal / u.m, u.E)), 6)
    -3080.0
    >>> round(float(magnitude_in(0.25 * u.rev, u.degree)))
    90
    """
    if not isinstance(value, u.Quantity) or not isinstance(unit, u.Unit):
        raise TypeError("Use a quantity and unit from the shared registry")
    if unit.dimensionless and u.Quantity(1, unit).to_base_units().units == u.radian:
        if value.to_base_units().units != u.radian:
            raise ValueError("Expected an explicit plane angle")
    try:
        return value.m_as(unit)
    except pint.DimensionalityError as exc:
        raise ValueError(f"Cannot convert {value.units} to {unit}") from exc
