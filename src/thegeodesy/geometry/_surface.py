"""Angles and signed arc lengths on a specified reference surface."""

from typing import NamedTuple

import numpy as np
from scipy.special import ellipeinc

from thegeodesy import u

from ._position import Ellipsoid, _exact, _latitude, _radii


class AuxiliaryLatitudes(NamedTuple):
    """Reduced, geocentric and equal-area latitudes on the surface, in radians."""

    reduced: u.Quantity
    geocentric: u.Quantity
    authalic: u.Quantity


def _surface(ellipsoid):
    if not isinstance(ellipsoid, Ellipsoid):
        raise TypeError("Specify an Ellipsoid")
    return 1 - ellipsoid.flattening


def _paired(*values):
    if len({v.shape for v in values if v.ndim}) > 1:
        raise ValueError("Provide matching shapes or scalar inputs")
    return np.broadcast_arrays(*values)


def _cos(phi):
    return np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))


def auxiliary_latitudes(latitude, *, ellipsoid):
    """Convert geodetic latitude to three auxiliary surface latitudes.

    Parameters
    ----------
    latitude : pint.Quantity
        Scalar or array of geodetic angles within ±90°.
    ellipsoid : Ellipsoid
        Reference surface. All conversions assume zero ellipsoidal height.

    Returns
    -------
    AuxiliaryLatitudes
        Angles in radians with the input shape. Use Position.spherical
        for geocentric latitude away from the surface.

    Raises
    ------
    TypeError, ValueError
        For an invalid surface, missing angle units or invalid values.

    Notes
    -----
    Multiply tan φ by b/a for reduced latitude and by (b/a)² for
    geocentric latitude. The sine of authalic latitude is the signed
    area fraction between equator and parallel relative to a hemisphere.
    Compute the small polar cap separately to retain near-pole angles.
    See Karney (2023), On auxiliary latitudes, equations (13)-(14),
    https://arxiv.org/abs/2212.05818.

    Examples
    --------
    >>> from thegeodesy import u
    >>> earth = Ellipsoid("WGS84", "Earth", 6378137*u.m, 1/298.257223563)
    >>> angles = auxiliary_latitudes(45*u.deg, ellipsoid=earth)
    >>> round(float(angles.geocentric.m_as(u.deg)), 5)
    44.80758
    """
    r = _surface(ellipsoid)
    phi = _latitude(latitude)
    if not ellipsoid.flattening:
        return AuxiliaryLatitudes(*(phi.copy() * u.rad for _ in range(3)))

    s, c = np.sin(phi), _cos(phi)
    reduced = np.arctan2(r * s, c)
    geocentric = np.arctan2(r * r * s, c)
    e2 = ellipsoid.eccentricity_squared
    e = np.sqrt(e2)
    d = np.hypot(c, r * s)
    # Area divided by pi*a². Subtract the two inverse hyperbolic
    # tangents analytically, with 1 - |sin φ| = cos²φ / (1 + |sin φ|).
    z = abs(s)
    diff = c * c / (1 + z)
    q = r * r * (z / d**2 + np.arcsinh(e * z / d) / e)
    cap = diff * (1 + e2 * z) / d**2 + r * r * np.arcsinh(e * diff / (r * d)) / e
    authalic = np.arctan2(np.copysign(q, s), np.sqrt(cap * (2 * q + cap)))
    return AuxiliaryLatitudes(reduced * u.rad, geocentric * u.rad, authalic * u.rad)


def meridian_arc(start, end, *, ellipsoid):
    """Measure signed distance northwards along a meridian.

    Parameters
    ----------
    start, end : pint.Quantity
        Geodetic latitudes within ±90°. Supply matching shapes or a scalar.
    ellipsoid : Ellipsoid
        Reference surface.

    Returns
    -------
    pint.Quantity
        Signed arc in metres, positive for an increasing latitude.
        Scalars expand to the shape of the other argument.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, pairing or surface.

    Notes
    -----
    Integrating the speed of (a cos β, b sin β) between reduced
    latitudes gives b times the difference of elliptic integrals
    of the second kind with parameter 1 - (a/b)². Near coincidence,
    integrate the meridian radius directly to avoid subtraction.
    See NIST DLMF §19.2, https://dlmf.nist.gov/19.2.
    """
    ratio = _surface(ellipsoid)
    a, b = _paired(_latitude(start), _latitude(end))
    span = b - a
    if not ellipsoid.flattening:
        return span * ellipsoid.semi_major_axis

    def primitive(phi):
        beta = np.arctan2(ratio * np.sin(phi), _cos(phi))
        return (
            ellipsoid._radius
            * ratio
            * ellipeinc(beta, -ellipsoid.second_eccentricity_squared)
        )

    result = np.asarray(primitive(b) - primitive(a))
    short = abs(span) < 0.01 * ratio
    if np.any(short):
        mid = (a[short] + b[short]) / 2
        half = span[short] / 2
        nodes, weights = np.polynomial.legendre.leggauss(5)
        integral = sum(
            w * _radii(ellipsoid, mid + x * half)[0]
            for x, w in zip(nodes, weights, strict=True)
        )
        result[short] = half * integral
    return result * u.m


def parallel_arc(latitude, longitude_span, *, ellipsoid):
    """Measure a signed arc along a geodetic parallel.

    Parameters
    ----------
    latitude : pint.Quantity
        Geodetic latitude within ±90°.
    longitude_span : pint.Quantity
        Unwrapped angular displacement, positive eastwards. Supply
        matching shapes or a scalar for either angular argument.
    ellipsoid : Ellipsoid
        Reference surface.

    Returns
    -------
    pint.Quantity
        Arc in metres, with scalar arguments expanded. The parallel
        radius is N cos φ for prime vertical radius N. A full turn
        measures the circumference. At a pole the arc is zero.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, pairing or surface.
    """
    _surface(ellipsoid)
    phi, span = _paired(_latitude(latitude), _exact(longitude_span, u.rad))
    return _radii(ellipsoid, phi)[1] * _cos(phi) * span * u.m
