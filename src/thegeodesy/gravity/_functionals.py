"""Linear functionals of a disturbing potential and its gradient."""

from typing import NamedTuple

import numpy as np

from thegeodesy.geometry._position import _latitude
from thegeodesy.metrology import u

from ._harmonics import HarmonicField, SelectedHarmonicField
from ._normal import _ACCEL, _POT, _values


class DisturbingFunctionals(NamedTuple):
    """Spherical gravity differences, first-order height and deflections.

    Attributes
    ----------
    spherical_disturbance, spherical_anomaly : pint.Quantity
        Inward radial disturbance and spherical gravity anomaly in m/s².
    height_anomaly : pint.Quantity
        First-order height in metres, positive upwards.
    north_deflection, east_deflection : pint.Quantity
        Deflection of the upward vertical in radians, positive towards
        geodetic north and east respectively.
    """

    spherical_disturbance: u.Quantity
    spherical_anomaly: u.Quantity
    height_anomaly: u.Quantity
    north_deflection: u.Quantity
    east_deflection: u.Quantity

    @property
    def deflection(self):
        """Return the non-negative first-order deflection magnitude in radians."""
        return np.hypot(self.north_deflection, self.east_deflection)


def _component(value, unit):
    """Exclude angular derivatives even where angles count as dimensionless."""
    result = _values(value, unit)
    if u.Quantity(1, value.units).to_base_units().units != unit:
        raise ValueError("Supply physical components without angular factors")
    return result


def disturbing_functionals(field, *, radius, normal_gravity, tilt, potential_offset):
    r"""Evaluate gravity differences, height and deflections from a disturbing field.

    Parameters
    ----------
    field : HarmonicField or SelectedHarmonicField
        Disturbing potential :math:`T` in m²/s² and its outward, spherical
        north and east gradient components in m/s² or equivalent units.
        Supply physical components along unit vectors at the same points.
        For a field evaluated by other means, construct `HarmonicField`
        directly from those four quantities.
    radius : pint.Quantity
        Positive geocentric radius at each point.
    normal_gravity : pint.Quantity
        Positive normal gravity magnitude :math:`\gamma` at each point.
    tilt : pint.Quantity
        Signed angle from the radial direction to the ellipsoidal normal,
        geodetic minus geocentric latitude. Use zero for a sphere. At a
        pole choose the same meridian as for the field components.
    potential_offset : pint.Quantity
        Additive potential for the height only, for example
        :math:`U_0-W_0`. Supply zero when no offset applies. When summing
        disjoint degree bands, apply a datum offset only once.

    Returns
    -------
    DisturbingFunctionals
        Paired results in m/s², metres and radians. Supply scalar inputs
        or non-empty arrays of the same shape. Scalars apply at every site.

    Raises
    ------
    TypeError
        For an invalid field type or missing units from the shared registry.
    ValueError
        For incompatible units or shapes, masked or non-finite inputs,
        non-positive radius or normal gravity, or tilt outside ±90°.
    FloatingPointError
        If evaluating a functional overflows.

    Notes
    -----
    With :math:`T_r` positive outwards, the spherical approximations and
    first-order Bruns height at the evaluation radius :math:`r` are [1]_

    .. math::

        \delta g_s=-T_r,\qquad \Delta g_s=\delta g_s-2T/r,\qquad
        \zeta=(T+\mathrm{offset})/\gamma.

    The radial disturbance differs in general from the difference of
    gravity magnitudes. The offset shifts the height reference only.
    No continuation to another surface is applied.

    The deflections refer to the ellipsoidal normal, which may differ
    from the normal-field vertical at height. To first order in the
    disturbing gradient, normalising the upward vertical removes the
    component along the reference normal. The horizontal change is the
    negative tangential gradient divided by
    :math:`\gamma`. Rotating the north axis by the tilt :math:`\alpha`
    leaves east unchanged and gives

    .. math::

        \xi=-(T_N\cos\alpha-T_r\sin\alpha)/\gamma,\qquad
        \eta=-T_E/\gamma.

    References
    ----------
    .. [1] Barthelmes, F. (2013). Definition of Functionals of the
       Geopotential and Their Calculation from Spherical Harmonic Models.
       GFZ STR 09/02, revised edition, equations (77), (78), (92),
       (104), (125) and (126). The height includes the specified offset.
       https://icgem.gfz.de/docs/str-0902-revised.pdf

    Examples
    --------
    A synthetic monopole has opposite spherical disturbance and anomaly.

    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import HarmonicField, disturbing_functionals
    >>> g = u.m / u.s**2
    >>> field = HarmonicField(6*u.m*g, -1e-6*g, 0*g, 0*g)
    >>> result = disturbing_functionals(field, radius=6000*u.km,
    ...     normal_gravity=10*g, tilt=0*u.rad, potential_offset=0*u.m*g)
    >>> float(result.spherical_anomaly.magnitude)
    -1e-06
    """
    if not isinstance(field, (HarmonicField, SelectedHarmonicField)):
        raise TypeError(
            "Supply a HarmonicField with the disturbing potential and gradient"
        )

    if any(value is None for value in field[:4]):
        raise ValueError("The disturbing field requires both potential and vector")

    potential = _component(field.potential, _POT)
    outward = _component(field.outward, _ACCEL)
    north = _component(field.north, _ACCEL)
    east = _component(field.east, _ACCEL)
    r = _component(radius, u.m)
    gamma = _component(normal_gravity, _ACCEL)
    angle = _latitude(tilt)
    offset = _component(potential_offset, _POT)

    values = (potential, outward, north, east, r, gamma, angle, offset)
    shapes = {a.shape for a in values if a.ndim}
    if len(shapes) > 1 or not all(a.size for a in values):
        raise ValueError("Pair non-empty equal shapes or scalars")
    if np.any(r <= 0) or np.any(gamma <= 0):
        raise ValueError("Radius and normal gravity must be positive")

    with np.errstate(over="raise", invalid="raise"):
        inward = -outward
        anomaly = inward - 2 * potential / r
        height = (potential + offset) / gamma
        cosine = np.where(np.abs(angle) == np.pi / 2, 0.0, np.cos(angle))
        geodetic_north = cosine * north - np.sin(angle) * outward
        xi = -geodetic_north / gamma
        eta = -east / gamma

    # Scalar components apply to the whole batch even if only one of
    # the other inputs (for example, tilt) varies between sites.
    shape = next(iter(shapes), ())
    return DisturbingFunctionals(
        np.broadcast_to(inward, shape) * _ACCEL,
        np.broadcast_to(anomaly, shape) * _ACCEL,
        np.broadcast_to(height, shape) * u.m,
        np.broadcast_to(xi, shape) * u.rad,
        np.broadcast_to(eta, shape) * u.rad,
    )
