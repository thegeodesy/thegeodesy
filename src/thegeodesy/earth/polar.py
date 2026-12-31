"""First-order radial gravity response to supplied polar motion."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pint

from thegeodesy import u
from thegeodesy.gravity._normal import _latitude, _values


class PolarResponse(NamedTuple):
    """Downward effect and pointwise partial derivatives at fixed other inputs.

    Attributes
    ----------
    effect : pint.Quantity
        Downward acceleration in m/s².
    d_latitude, d_longitude, d_xp, d_yp : pint.Quantity
        Sensitivities in m/s² per radian.
    d_rotation_rate : pint.Quantity
        Sensitivity in m/s² per rad/s.
    d_radius : pint.Quantity
        Sensitivity in m/s² per metre.
    d_elastic_factor : pint.Quantity
        Sensitivity in m/s² per unit factor.
    d_reference_xp, d_reference_yp : pint.Quantity or None
        Sensitivities in m/s² per radian when a reference is supplied.
    """

    effect: u.Quantity
    d_latitude: u.Quantity
    d_longitude: u.Quantity
    d_xp: u.Quantity
    d_yp: u.Quantity
    d_rotation_rate: u.Quantity
    d_radius: u.Quantity
    d_elastic_factor: u.Quantity
    d_reference_xp: u.Quantity | None
    d_reference_yp: u.Quantity | None


def _physical(value, unit):
    values = _values(value, unit)
    if u.Quantity(1, value.units).to_base_units().units != unit:
        raise ValueError(f"Expected units equivalent to {unit}")
    return values


def _check_factor_magnitude(value, dtype_error=ValueError):
    if np.ma.is_masked(value):
        raise ValueError("Supply unmasked elastic factors")
    values = np.asarray(value)
    if values.dtype.kind not in "iuf":
        raise dtype_error("Supply a real numerical elastic factor")
    if not np.isfinite(values).all():
        raise ValueError("Supply finite real numerical elastic factors")


def _factor_values(value):
    """Validate components before NumPy can discard units, masks or booleans."""
    if isinstance(value, pint.Quantity):
        _check_factor_magnitude(value.magnitude)
        # Angles are dimensionless in Pint but retain a base unit.
        if not value.unitless:
            raise ValueError("Supply a unitless elastic factor")
        return value.m_as("dimensionless")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_factor_values(item) for item in value]
    _check_factor_magnitude(value, dtype_error=TypeError)
    return value


def polar_response(
    latitude,
    longitude,
    xp,
    yp,
    *,
    rotation_rate,
    radius,
    elastic_factor,
    reference=None,
):
    r"""Evaluate the downward gravity effect of polar motion.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Geocentric latitude within ±90 degrees and east longitude from
        Greenwich (periodic), both in angular units.
    xp, yp : pint.Quantity
        Small absolute IERS pole angles towards Greenwich and 90 degrees
        west respectively [1]_. Use radians, arcseconds or equivalent.
    rotation_rate : pint.Quantity
        Angular speed in rad/s or equivalent, positive.
    radius : pint.Quantity
        Positive geocentric distance in length units.
    elastic_factor : float, array_like or pint.Quantity
        Unitless multiplier of the rigid response. Numeric percentages are accepted.
        Angles and Boolean magnitudes are invalid.
    reference : tuple of two pint.Quantity, optional
        Reference (xp, yp) in the same axes. Subtract it before evaluation.
        Omit for the absolute response relative to the terrestrial z axis.

    Returns
    -------
    PolarResponse
        Effect and partial derivatives with the common input shape.
        The additive gravity correction would have the opposite sign.

    Raises
    ------
    TypeError, ValueError
        For invalid units, ranges, non-real, masked, non-finite or empty
        inputs, incomplete reference or unequal non-scalar shapes.

    Notes
    -----
    Supply scalars or arrays aligned by the caller at the same epochs
    on a common time scale. Scalars apply throughout. No interpolation
    or gap detection from timestamps is performed. Represent missing
    coverage by a mask or NaN so evaluation fails.

    For radial unit vector n and spin axis a, centrifugal potential is
    :math:`\omega^2 r^2 [1-(a\cdot n)^2]/2`. Take the negative radial
    derivative for downward acceleration. Perturb a by (dx, -dy, 0)
    in radians and retain the linear term. Multiplication by factor f gives
    :math:`f\omega^2 r\sin(2\phi)(dx\cos\lambda-dy\sin\lambda)`.
    This excludes ocean loading and any choice of secular pole model.

    References
    ----------
    .. [1] IERS Conventions (2010), Technical Note 36, chapter 5,
       equation (5.3), polar motion matrix.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.earth.polar import polar_response
    >>> result = polar_response(45*u.degree, 0*u.degree, 1*u.microradian,
    ...     0*u.arcsec, rotation_rate=7e-5*u.rad/u.s, radius=6000*u.km,
    ...     elastic_factor=1.1)
    >>> round(float(result.effect.m_as(u.nm/u.s**2)), 2)
    32.34
    """
    phi = _latitude(latitude)
    lam = _values(longitude, u.rad)
    x, y = _values(xp, u.rad), _values(yp, u.rad)
    omega = _physical(rotation_rate, u.rad / u.s)
    r = _physical(radius, u.m)
    if np.any(omega <= 0) or np.any(r <= 0):
        raise ValueError("Supply positive rotation speed and radius")
    if isinstance(elastic_factor, u.Quantity):
        _check_factor_magnitude(elastic_factor.magnitude)
    else:
        elastic_factor = u.Quantity(_factor_values(elastic_factor), u.dimensionless)
    factor = _physical(elastic_factor, u.dimensionless)

    inputs = [phi, lam, x, y, omega, r, factor]
    if reference is not None:
        if not isinstance(reference, tuple) or len(reference) != 2:
            raise ValueError("Supply a reference pair (xp, yp)")
        inputs.extend(_values(angle, u.rad) for angle in reference)
    if any(a.size == 0 for a in inputs) or len({a.shape for a in inputs if a.ndim}) > 1:
        raise ValueError("Supply non-empty aligned samples or scalars")
    phi, lam, x, y, omega, r, factor, *pole = np.broadcast_arrays(*inputs)
    if pole:
        x, y = x - pole[0], y - pole[1]

    c, s = np.cos(lam), np.sin(lam)
    projection = x * c - y * s
    latitude_term = np.where(abs(phi) == np.pi / 2, 0.0, np.sin(2 * phi))
    geometry = latitude_term * projection
    scale = factor * omega**2 * r
    acceleration = u.m / u.s**2
    angular = acceleration / u.rad
    dx = scale * latitude_term * c * angular
    dy = -scale * latitude_term * s * angular
    return PolarResponse(
        scale * geometry * acceleration,
        2 * scale * np.cos(2 * phi) * projection * angular,
        -scale * latitude_term * (x * s + y * c) * angular,
        dx,
        dy,
        2 * factor * omega * r * geometry * (acceleration / (u.rad / u.s)),
        factor * omega**2 * geometry * (acceleration / u.m),
        omega**2 * r * geometry * acceleration,
        -dx if pole else None,
        -dy if pole else None,
    )
