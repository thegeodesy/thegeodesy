"""Reference pressure and the lower U.S. Standard Atmosphere, 1976."""

from typing import NamedTuple

import numpy as np

from thegeodesy import u
from thegeodesy.conventions import constants
from thegeodesy.gravity._normal import _values

# Molecular-scale temperatures (K) and gradients (K/m) at the layer
# bases (geopotential metres). USSA76, Table 4 and equation (23).
_BASE = np.array([0, 11_000, 20_000, 32_000, 47_000, 51_000, 71_000])
_TEMPERATURE = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65])
_LAPSE = np.array([-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002])
_M_OVER_R = 28.9644 / 8314.32  # kg/kmol divided by J/(kmol K), USSA76 pp. 3, 9
_G0 = float(constants.g0.m_as(u.m / u.s**2))


def _pressure_ratio(distance, temperature, lapse):
    """Integrate the hydrostatic equation, including isothermal layers."""
    scaled = distance / temperature
    integral = np.divide(
        np.log1p(lapse * scaled), lapse, out=np.array(scaled), where=lapse != 0
    )
    return np.exp(-_G0 * _M_OVER_R * integral)


# Propagate pressure (Pa) without rounding between layers. The alternative
# uses the printed base pressures from Table I above sea level.
_PRESSURE = np.empty(_BASE.size)
_PRESSURE[0] = 101325
_PRESSURE[1:] = _PRESSURE[0] * np.cumprod(
    _pressure_ratio(np.diff(_BASE), _TEMPERATURE[:-1], _LAPSE[:-1])
)
_TABULATED = np.array([101325, 22632, 5474.8, 868.01, 110.90, 66.938, 3.9564])


class ReferencePressure(NamedTuple):
    """Atmospheric reference pressure and its signed height derivative.

    Attributes
    ----------
    pressure : pint.Quantity
        Pressure in Pa, with the shape and order of the supplied heights.
    height_derivative : pint.Quantity
        Change in pressure per metre upwards in the supplied height
        system, in Pa/m, with the same shape as the pressure.
    """

    pressure: u.Quantity
    height_derivative: u.Quantity


def _pressure_height(height):
    """Convert a scalar or vector of lengths to metres."""
    if not isinstance(height, u.Quantity):
        raise TypeError("Supply heights in the shared unit registry")
    if np.ma.is_masked(height.magnitude):
        raise ValueError("Supply unmasked heights")
    values = np.asarray(height.magnitude)
    if values.dtype.kind not in "iuf":
        raise ValueError("Supply real numerical heights")
    if values.ndim > 1 or not values.size:
        raise ValueError("Supply a scalar height or a non-empty vector of heights")
    # Root units retain radians and are independent of Pint's default system.
    _, root_units = u.get_root_units(height.units)
    if root_units != u.m:
        raise ValueError("Supply heights in length units without angular factors")
    # Promote small types for conversion but retain wider inputs through
    # the domain check, even one representable step beyond a limit.
    dtype = np.result_type(values.dtype, np.float64)
    metres = u.Quantity(values.astype(dtype, copy=False), height.units).m_as(u.m)
    if not np.isfinite(metres).all():
        raise ValueError("Supply finite heights")
    return np.asarray(metres)


def reference_pressure(physical_height):
    r"""Return the rounded single-layer reference pressure at physical height.

    Parameters
    ----------
    physical_height : pint.Quantity
        Physical height above sea level, positive upwards, in length units
        from the shared registry. Supply a finite, unmasked real scalar or
        non-empty vector in the closed interval [-2000, 11000] m.

    Returns
    -------
    ReferencePressure
        Pressure in Pa and its derivative with respect to physical height
        in Pa/m, in input shape and order. Pressure decreases upwards.
        At the endpoints the derivative is taken from within the layer.

    Raises
    ------
    TypeError
        If the height lacks units or uses a different registry.
    ValueError
        For incompatible units, invalid values or shapes, or any height
        outside the interval after conversion to metres.

    Notes
    -----
    The lapse rate and limits follow the lowest constant-gradient region
    of ISO 2533:1975 [1]_. The standard uses geopotential altitude. This
    prescription [2]_ uses the supplied physical height :math:`H` in metres
    directly and fixes the rounded exponent :math:`n=5.2559`. With sea-level
    temperature :math:`T_0=288.15` K and lapse magnitude :math:`a=0.0065` K/m,
    the pressure and its derivative are

    .. math::

        p = 101325 (1-aH/T_0)^n, \qquad
        \frac{dp}{dH} = -\frac{n a p}{T_0-aH}.

    This static reference requires no observation or epoch. Use
    ``ussa76_pressure`` for the layered model at geopotential height.

    References
    ----------
    .. [1] ISO (1975). Standard Atmosphere, ISO 2533:1975, first edition,
       Tables 1 and 4, section 2.7, equation (12).
       https://www.iso.org/standard/7472.html
    .. [2] gMeterPy 0.0.6, ``normal_pressure``, physical-height convention.
       https://github.com/thegeodesy/gmeterpy/blob/660db8ccd570e621f09ebf0431791660ecf884ed/src/gmeterpy/models/atmosphere.py

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import reference_pressure
    >>> result = reference_pressure(physical_height=1 * u.km)
    >>> print(f"{result.pressure.m_as(u.Pa):.3f} Pa")
    89874.522 Pa
    >>> print(f"{result.height_derivative.m_as(u.Pa / u.m):.3f} Pa/m")
    -10.902 Pa/m
    """
    height = _pressure_height(physical_height)
    if np.any((height < -2000) | (height > 11000)):
        raise ValueError("Physical height must be in [-2000, 11000] m")

    lapse = 0.0065
    temperature = 288.15
    exponent = 5.2559
    height = height.astype(float, copy=False)
    pressure = 101325 * (1 - lapse * height / temperature) ** exponent
    derivative = -exponent * lapse * pressure / (temperature - lapse * height)
    return ReferencePressure(
        u.Quantity(pressure, u.Pa), u.Quantity(derivative, u.Pa / u.m)
    )


def ussa76_pressure(geopotential_height):
    r"""Return continuous pressure in the lower U.S. Standard Atmosphere, 1976.

    Parameters
    ----------
    geopotential_height : pint.Quantity
        Geopotential height above mean sea level, positive upwards, in
        length units from the shared registry. Supply a finite, unmasked
        real scalar or non-empty vector in the closed interval
        [-5000, 84852] m. Convert geometric altitude before calling.

    Returns
    -------
    ReferencePressure
        Pressure in Pa and its derivative with respect to geopotential
        height in Pa/m, in input shape and order. Pressure decreases upwards.
        At the endpoints the derivative is taken from within the domain.

    Raises
    ------
    TypeError
        If the height lacks units or uses a different registry.
    ValueError
        For incompatible units, invalid values or shapes, or any height
        outside the interval after conversion to metres.

    Notes
    -----
    Geopotential height :math:`H` is the geopotential difference divided
    by standard gravity :math:`g_0=9.80665` m/s². Hydrostatic equilibrium
    gives :math:`dp/dH=-g_0\rho` for mass density :math:`\rho` [1]_, [2]_.
    Pressure propagates from 101325 Pa at sea level without rounding at
    layer boundaries. The lower layer includes each shared boundary at
    11, 20, 32, 47, 51 and 71 km. Pressure and its derivative are continuous
    there. The first layer extends down to -5 km.

    Starting at 288.15 K at sea level, the molecular-scale temperature
    gradients in successive layers are -6.5, 0, 1, 2.8, 0, -2.8 and -2 K/km.
    This static model uses :math:`M_0=28.9644` kg/kmol and
    :math:`R^*=8314.32` J/(kmol K), as in ``ussa76_density``. Its optional
    tabulated pressures introduce jumps and are only available for density.

    References
    ----------
    .. [1] NOAA, NASA and USAF (1976). U.S. Standard Atmosphere, 1976.
       NOAA-S/T 76-1562, NASA-TM-X-74335. Part 1, lower atmosphere.
       https://ntrs.nasa.gov/citations/19770009539
    .. [2] Carmichael, R. L. (2020). The Hydrostatic Equations, equations
       (7)-(15). Public Domain Aeronautical Software.
       https://www.pdas.com/hydro.pdf

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import ussa76_pressure
    >>> result = ussa76_pressure(geopotential_height=[0, 1, 11] * u.km)
    >>> result.pressure.m_as(u.Pa).round(3).tolist()
    [101325.0, 89874.571, 22632.064]
    >>> result.height_derivative.m_as(u.Pa / u.m).round(3).tolist()
    [-12.013, -10.901, -3.569]
    """
    height = _pressure_height(geopotential_height)
    pressure, density = _ussa76(height, tabulated_pressure=False)
    return ReferencePressure(
        u.Quantity(pressure, u.Pa), u.Quantity(-_G0 * density, u.Pa / u.m)
    )


def ussa76_density(geopotential_height, *, tabulated_pressure=False):
    r"""Return air density in the lower U.S. Standard Atmosphere, 1976.

    Parameters
    ----------
    geopotential_height : pint.Quantity
        Geopotential height H above mean sea level, scalar or array in
        length units, from -5000 m to 84852 m inclusive. H is the
        geopotential difference divided by standard gravity. Convert
        geometric altitude to H before calling.
    tabulated_pressure : bool, optional
        By default, propagate pressure continuously from sea level.
        Set to True to start each higher layer at the pressure printed
        in Table I [1]_, reproducing the convention used by PyGeoid [2]_.
        This introduces small jumps immediately above the layer bases.

    Returns
    -------
    pint.Quantity
        Mass density in kg/m³ with the shape of the input.

    Raises
    ------
    TypeError, ValueError
        For invalid units, non-finite or out-of-range heights, or a
        non-boolean pressure option.

    Notes
    -----
    Compare heights in metres after unit conversion. At an exact shared
    boundary the lower layer supplies the value. The first
    layer extends down to -5 km. For distance :math:`d=H-H_b` from a
    layer base, molecular-scale temperature and mass density are [1]_

    .. math::

        T_M = T_b + L_b d,\qquad \rho = \frac{p M_0}{R^* T_M}.

    With :math:`A = g_0 M_0 / R^*`, the pressure is
    :math:`p_b (T_b/T_M)^{A/L_b}` for non-zero lapse rate and
    :math:`p_b \exp(-A d/T_b)` for an isothermal layer.
    Use the model values :math:`g_0 = 9.80665` m/s²,
    :math:`M_0 = 28.9644` kg/kmol and :math:`R^* = 8314.32` J/(kmol K).

    References
    ----------
    .. [1] NOAA, NASA and USAF (1976). U.S. Standard Atmosphere, 1976.
       NOAA-S/T 76-1562, NASA-TM-X-74335. Part 1, Table 4, equations
       (23), (33a), (33b) and (42). Part 4, Table I, geopotential altitude.
       https://ntrs.nasa.gov/citations/19770009539
    .. [2] PyGeoid's atmospheric density routine credits the implementation
       by mattljc at https://github.com/mattljc/atmosphere-py.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import ussa76_density
    >>> density = ussa76_density([0, 11, 20] * u.km)
    >>> density.m_as(u.kg / u.m**3).round(5).tolist()
    [1.225, 0.36392, 0.08803]
    """
    if not isinstance(tabulated_pressure, bool):
        raise TypeError("Expected a boolean pressure option")
    height = _values(geopotential_height, u.m)
    _, density = _ussa76(height, tabulated_pressure=tabulated_pressure)
    return u.Quantity(density, u.kg / u.m**3)


def _ussa76(height, *, tabulated_pressure):
    """Evaluate pressure (Pa) and density (kg/m³) at geopotential heights (m)."""
    if np.any((height < -5000) | (height > 84852)):
        raise ValueError("Geopotential height must be in [-5000, 84852] m")

    height = height.astype(float, copy=False)
    layer = np.searchsorted(_BASE[1:], height, side="left")
    distance = height - _BASE[layer]
    base_temperature = _TEMPERATURE[layer]
    lapse = _LAPSE[layer]
    temperature = base_temperature + lapse * distance
    base_pressure = _TABULATED if tabulated_pressure else _PRESSURE
    pressure = base_pressure[layer] * _pressure_ratio(distance, base_temperature, lapse)
    return pressure, pressure * _M_OVER_R / temperature
