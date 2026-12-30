"""Lower layers of the U.S. Standard Atmosphere, 1976."""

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
    if np.any((height < -5000) | (height > 84852)):
        raise ValueError("Geopotential height must be in [-5000, 84852] m")

    layer = np.searchsorted(_BASE[1:], height, side="left")
    distance = height - _BASE[layer]
    base_temperature = _TEMPERATURE[layer]
    lapse = _LAPSE[layer]
    temperature = base_temperature + lapse * distance
    base_pressure = _TABULATED if tabulated_pressure else _PRESSURE
    pressure = base_pressure[layer] * _pressure_ratio(distance, base_temperature, lapse)
    return u.Quantity(pressure * _M_OVER_R / temperature, u.kg / u.m**3)
