"""Finite angles between gravity vectors in a common body-fixed frame."""

from typing import NamedTuple

import numpy as np

from thegeodesy.metrology import u

from ._functionals import _component
from ._normal import _ACCEL
from ._tensor import spherical_frame


class FiniteDeflection(NamedTuple):
    """Unsigned separation and signed meridian and east-plane angles in radians."""

    angle: u.Quantity
    north: u.Quantity
    east: u.Quantity


def _unit(vector):
    v = _component(vector, _ACCEL)
    if v.ndim == 0 or v.shape[-1] != 3 or not v.size:
        raise ValueError("Supply non-empty Cartesian vectors on the last axis")
    scale = np.max(np.abs(v), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Deflection is undefined for a null vector")
    v = v / scale
    return v / np.hypot(np.hypot(v[..., :1], v[..., 1:2]), v[..., 2:])


def finite_deflection(gravity, reference, latitude, longitude):
    r"""Compare finite directions of two gravity vectors at a common point.

    Parameters
    ----------
    gravity, reference : pint.Quantity
        Cartesian acceleration vectors in the same body-fixed frame,
        shape (*site_shape, 3), in acceleration units. Both must be
        nonzero. A single vector broadcasts across sites.
    latitude, longitude : pint.Quantity
        Geocentric latitude and east longitude at each site, in angular
        units. Supply a scalar or the matching site shape. At a pole the
        chosen meridian determines north and east.

    Returns
    -------
    FiniteDeflection
        Unsigned angle in [0, pi] and signed angles in (-pi, pi] between
        the upward verticals (-reference, -gravity) projected separately
        onto the outward-north and outward-east planes. A positive
        north/east angle turns the reference upward vertical in that
        direction. If either projection is zero within the
        rounding error of the frame transformation, its signed angle is
        undefined (NaN). The full angle remains defined. Opposite nonzero
        projections have angle +pi by convention.

    Raises
    ------
    TypeError, ValueError
        For invalid units, incompatible site shapes, null vectors or
        non-finite inputs.

    Notes
    -----
    Normalise by a component scale before computing
    atan2(norm(cross), dot), avoiding loss near alignment or opposition.
    For a pair of planar projections, atan2(signed cross, dot) gives the
    signed change. This is a geometric comparison of supplied vectors,
    not an inference about a gravity service, ellipsoid or small-angle
    height convention. At antipodal directions the full unsigned angle
    is defined but its derivative is not unique.

    Examples
    --------
    >>> from thegeodesy import u
    >>> acc = u.m/u.s**2
    >>> d = finite_deflection([-1,0,-1]*acc, [-1,0,0]*acc, 0*u.rad, 0*u.rad)
    >>> round(float(d.north.m_as(u.rad)), 6)
    0.785398
    """
    g, ref = _unit(gravity), _unit(reference)
    if g.ndim > 1 and ref.ndim > 1 and g.shape != ref.shape:
        raise ValueError("Pair equal vector shapes or supply a single vector")
    g, ref = np.broadcast_arrays(g, ref)
    frame = spherical_frame(latitude, longitude)
    if frame.shape[:-2] not in ((), g.shape[:-1]):
        raise ValueError("Supply matching site shapes or scalar angles")
    dot = np.einsum("...i,...i->...", g, ref)
    cross = np.cross(ref, g)
    norm = np.hypot(np.hypot(cross[..., 0], cross[..., 1]), cross[..., 2])
    angle = np.arctan2(norm, dot)
    # Both accelerations are reversed to upward verticals.
    v = -np.einsum("...ij,...j->...i", frame, g)
    w = -np.einsum("...ij,...j->...i", frame, ref)

    # A three-term dot product can lose a zero projection to rounding.
    # Allow for normalisation and frame arithmetic, scaling each bound by
    # the absolute sum so tiny, directly resolved components remain usable.
    def error(vector):
        return (
            8
            * np.finfo(float).eps
            * np.einsum("...ij,...j->...i", np.abs(frame), np.abs(vector))
        )

    dv, dw = error(g), error(ref)

    def projection(i):
        a, b = np.hypot(v[..., 0], v[..., i]), np.hypot(w[..., 0], w[..., i])
        valid = (a > np.hypot(dv[..., 0], dv[..., i])) & (
            b > np.hypot(dw[..., 0], dw[..., i])
        )
        a, b = np.where(valid, a, 1), np.where(valid, b, 1)
        vu, vi = v[..., 0] / a, v[..., i] / a
        wu, wi = w[..., 0] / b, w[..., i] / b
        sine = wu * vi - wi * vu
        cosine = wu * vu + wi * vi
        signed = np.arctan2(sine, cosine)
        signed = np.where(signed == -np.pi, np.pi, signed)
        return np.where(valid, signed, np.nan) * u.rad

    return FiniteDeflection(angle * u.rad, projection(1), projection(2))
