"""Newtonian monopole and rotation about the body-fixed z axis."""

from dataclasses import dataclass

import numpy as np

from thegeodesy.data import ObservationVector
from thegeodesy.fields import (
    FieldSites,
    ScalarDerivatives,
    ScalarSamples,
    TensorSamples,
    VectorSamples,
)
from thegeodesy.metrology import Quantity, u

from ._level import _GM, _RATE
from ._normal import _ACCEL, _POT
from ._observations import _fractional, _measured


def _coordinates(sites, body):
    if not isinstance(sites, FieldSites) or body != sites.body:
        raise ValueError("Sites and model must identify the same body")
    xyz = sites.xyz
    return tuple(xyz[np.arange(i, 3 * len(sites.ids), 3)] for i in range(3))


def _direction(xyz, r):
    # dn = (dx - n dr)/r. Subtract before scaling so an axial
    # displacement has exactly zero effect on the axis direction.
    radius = r.nominal
    zero = 0 * radius
    dr = r.with_nominal(zero)
    for x in xyz:
        n = x.nominal / radius
        yield ((x.with_nominal(zero) - dr * n) / radius).with_nominal(n)


def _potential(sites, value, acceleration, upper):
    def row(q):
        return ObservationVector(sites.ids, q)

    gradient = VectorSamples(sites, tuple(map(row, acceleration)), sites.frame)
    tensor = tuple(map(row, upper))
    hessian = TensorSamples(
        sites, tuple(tensor[i] for i in (0, 1, 2, 1, 3, 4, 2, 4, 5)), sites.frame
    )
    return ScalarDerivatives(ScalarSamples(sites, row(value)), gradient, hessian)


def monopole(sites, gm, *, body):
    """Evaluate the potential and Cartesian derivatives of a point mass.

    Parameters
    ----------
    sites : FieldSites
        Dated body-fixed positions relative to the mass centre.
    gm : Quantity or pint.Quantity
        Positive scalar gravitational parameter in units of m³/s².
        A Pint value is exact. The parameter is constant over all epochs.
    body : str
        Central body of all sites.

    Returns
    -------
    ScalarDerivatives
        Potential V = GM/r in m²/s², acceleration -GM n/r² in m/s² and
        Hessian GM (3 n nᵀ - I)/r³ in s⁻² with outward unit radial vector
        n = x/r. First-order effects include GM and coordinates. Rotation
        and higher degrees are excluded.

    Raises
    ------
    TypeError, ValueError
        For incompatible sites, body, units or gravitational parameter.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> ell = Ellipsoid("sphere","test",6000*u.km,0)
    >>> p = Position([6000,0,0]*u.km,ell,"F",Epoch(2451545,scale="tt"))
    >>> sites = FieldSites({"visit":Site("pier",p)})
    >>> field = monopole(sites,3.6e14*u.m**3/u.s**2,body="test")
    >>> radial_gravity(field).inward.values.nominal.m_as(u.m/u.s**2).tolist()
    [10.0]
    """
    xyz = _coordinates(sites, body)
    mass = _measured(gm, _GM)
    if mass.nominal.shape or mass.nominal.magnitude <= 0:
        raise ValueError("Expected a positive scalar gravitational parameter")
    r = sites.radii
    n = tuple(_direction(xyz, r))
    # Combine fractional effects before physical scaling. A common
    # change dGM/GM = 2 dr/r then cancels exactly in acceleration.
    dm, dr = _fractional(mass), _fractional(r)

    def term(power):
        nominal = mass.nominal / r.nominal**power
        return ((dm - power * dr) * nominal).with_nominal(nominal)

    v, g, scale = (term(k) for k in (1, 2, 3))
    h = tuple(
        scale * (3 * n[i] * n[j] - int(i == j)) for i in range(3) for j in range(i, 3)
    )
    return _potential(sites, v, tuple(-g * a for a in n), h)


def centrifugal(sites, omega, *, body):
    """Evaluate the centrifugal potential and its Cartesian derivatives.

    Parameters
    ----------
    sites : FieldSites
        Body-fixed sites in a right-handed frame with rotation axis z.
    omega : Quantity or pint.Quantity
        Nonnegative scalar angular speed with angle per time units, held
        constant across epochs. A Pint value is exact.
    body : str
        Central body of all sites.

    Returns
    -------
    ScalarDerivatives
        Potential ω²(x²+y²)/2 in m²/s², acceleration ω²(x,y,0) in m/s²
        and Hessian ω² diag(1,1,0) in s⁻². Propagate position and rate
        responses to first order. Add once to gravitation to obtain
        gravity in this uniformly rotating frame.

    Raises
    ------
    TypeError, ValueError
        For incompatible body, coordinates or angular speed.
    """
    x, y, _ = _coordinates(sites, body)
    rate = _measured(omega, _RATE)
    raw = omega.nominal if isinstance(omega, Quantity) else omega
    if (
        raw.to_base_units().units != _RATE
        or rate.nominal.shape
        or rate.nominal.magnitude < 0
    ):
        raise ValueError("Expected a nonnegative scalar angular rate")
    speed = rate / (1 * u.rad)
    w2 = speed * speed
    v = w2 * (x * x + y * y) * 0.5
    k = w2 * np.ones(len(sites.ids))
    a0 = Quantity.exact(np.zeros(len(sites.ids)) * _ACCEL)
    h0 = Quantity.exact(np.zeros(len(sites.ids)) / u.s**2)
    return _potential(sites, v, (w2 * x, w2 * y, a0), (k, h0, h0, k, h0, h0))


@dataclass(frozen=True, slots=True, eq=False)
class RadialGravity:
    """Store potential and inward radial acceleration on shared sites.

    Parameters
    ----------
    sites : FieldSites
        Ordered evaluation locations.
    potential, inward : ObservationVector
        Potential in units of m²/s² and inward radial component of
        acceleration in units of m/s², with identical order and masks.
        Values can represent a full field or a signed residual.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, support, order or mask.
    """

    sites: FieldSites
    potential: ObservationVector
    inward: ObservationVector

    def __post_init__(self):
        for row, unit in ((self.potential, _POT), (self.inward, _ACCEL)):
            ScalarSamples(self.sites, row)
            row.values.to(unit)
        if self.potential.mask != self.inward.mask:
            raise ValueError("Mismatched field masks")


def radial_gravity(field):
    """Project a potential gradient onto the inward geocentric direction.

    Parameters
    ----------
    field : ScalarDerivatives
        Potential with a gradient in body-fixed Cartesian axes.

    Returns
    -------
    RadialGravity
        Potential in its input unit and signed inward acceleration
        -x·∇V/r in m/s², including the response of the projection to
        position. This component can differ from the acceleration norm.

    Raises
    ------
    TypeError, ValueError
        For unavailable gradient or incompatible frame or units.
    """
    if not isinstance(field, ScalarDerivatives) or field.gradient is None:
        raise ValueError("A potential gradient is required")
    s = field.samples.sites
    if field.gradient.frame != s.frame:
        raise ValueError("Use body-fixed gradient components")
    x, y, z = _direction(_coordinates(s, s.body), s.radii)
    a, b, c = (v.values.to(_ACCEL) for v in field.gradient.components)
    g = -(x * a + y * b + z * c)
    return RadialGravity(
        s, field.samples.rows, ObservationVector(s.ids, g, field.samples.rows.mask)
    )
