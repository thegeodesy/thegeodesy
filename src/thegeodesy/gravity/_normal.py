"""Somigliana, closed-form and external harmonic normal fields."""

from numbers import Integral
from typing import NamedTuple

import numpy as np
from scipy.special import eval_legendre

from thegeodesy.metrology import magnitude_in, u

from ._level import GRS80, LevelEllipsoid, _q_prime_scaled, _q_scaled

_ACCEL = u.m / u.s**2
_POT = u.m**2 / u.s**2


def _values(q, unit):
    if not isinstance(q, u.Quantity):
        raise TypeError("Supply coordinates in the shared unit registry")
    if np.ma.is_masked(q.magnitude):
        raise ValueError("Select unmasked coordinates before evaluation")
    values = np.asarray(q.magnitude)
    if values.dtype.kind not in "iuf":
        raise ValueError("Supply real numerical coordinates")
    converted = magnitude_in(
        u.Quantity(values.astype(float, copy=False), q.units), unit
    )
    if not np.isfinite(converted).all():
        raise ValueError("Supply finite real coordinates")
    return np.asarray(converted)


def _latitude(latitude):
    phi = _values(latitude, u.rad)
    if np.any(abs(phi) > np.pi / 2):
        raise ValueError("Latitude must be within [-90, 90] degrees")
    return phi


def _pair(latitude, length):
    angle = _latitude(latitude)
    distance = _values(length, u.m)
    if np.any(distance <= 0):
        raise ValueError("Expected positive lengths")
    if angle.ndim and distance.ndim and angle.shape != distance.shape:
        raise ValueError("Pair coordinates of equal shape or supply a scalar")
    return angle, distance


def _surface(phi, field):
    s2 = np.sin(phi) ** 2
    return (
        field.equatorial_gravity.magnitude
        * (1 + field.somigliana_constant * s2)
        / np.sqrt(1 - field.e2 * s2)
    )


def surface_gravity(latitude, *, field=GRS80):
    r"""Evaluate Somigliana's normal gravity on the level ellipsoid.

    Parameters
    ----------
    latitude : pint.Quantity
        Geodetic latitude in angular units, scalar or array, within
        [-90, 90] degrees.
    field : LevelEllipsoid, default GRS80
        Normal field with conventional parameters.

    Returns
    -------
    pint.Quantity
        Magnitude in m/s², with the latitude shape. With equatorial
        gravity :math:`\gamma_e` and Somigliana constant :math:`k`,

        .. math::

           \gamma_0 = \gamma_e (1+k\sin^2\phi) / \sqrt{1-e^2\sin^2\phi}.

    References
    ----------
    Moritz, H. (2000). Geodetic Reference System 1980.
    https://doi.org/10.1007/s001900050278

    Examples
    --------
    >>> from thegeodesy import u
    >>> round(float(surface_gravity(45*u.deg).magnitude), 8)
    9.8061992
    """
    return _surface(_latitude(latitude), field) * _ACCEL


class NormalField(NamedTuple):
    """Gravitational and total potentials (m²/s²) and gravity magnitude (m/s²)."""

    gravitational_potential: u.Quantity
    gravity_potential: u.Quantity
    gravity: u.Quantity


def _confocal(s, c, axis, field):
    # Scaled ratios avoid the removable singularity at linear eccentricity E=0.
    a, b = float(field.a.magnitude), float(field.b.magnitude)
    e2 = field.e2 * a * a
    w2 = field._omega**2
    t2 = e2 / axis**2
    q0 = _q_scaled(e2 / b**2)
    q = (b / axis) ** 3 * _q_scaled(t2) / q0
    eq_prime = b * (b / axis) ** 2 * _q_prime_scaled(t2) / q0
    scaled_atan = np.arctan(np.sqrt(e2) / axis) / np.sqrt(e2) if e2 else 1 / axis
    v = field._gm * scaled_atan + w2 * a * a * q * (s * s - 1 / 3) / 2
    major2 = axis**2 + e2
    potential = v + w2 * major2 * c * c / 2

    metric2 = axis**2 + e2 * s * s
    radial = (
        field._gm + w2 * a * a * eq_prime * (s * s - 1 / 3) / 2
    ) / major2 - w2 * axis * c * c
    transverse = w2 * (a * a * q - major2) * s * c
    gravity = np.sqrt((major2 * radial**2 + transverse**2) / metric2)
    return v, potential, gravity


def normal_field(beta, axis, *, field=GRS80):
    r"""Evaluate the closed normal field in confocal coordinates.

    Parameters
    ----------
    beta : pint.Quantity
        Reduced latitude of the confocal ellipsoid through the point,
        in [-90, 90] degrees. This differs from geodetic latitude.
    axis : pint.Quantity
        Positive semi-minor axis of that confocal ellipsoid, with length
        units. Pair equal shapes or supply a scalar for either argument.
    field : LevelEllipsoid, default GRS80
        Reference field with linear eccentricity E and polar radius b.

    Returns
    -------
    NormalField
        Potentials and magnitude of the total gradient at each point.
        Interior values continue the exterior formula mathematically.

    Notes
    -----
    For confocal axis :math:`v`, the gravitational part is

    .. math::

       V = \frac{GM}{E}\arctan(E/v) +
       \frac{\omega^2a^2}{2}\frac{q(E/v)}{q(E/b)}(\sin^2\beta-1/3).

    Add :math:`\omega^2(v^2+E^2)\cos^2\beta/2` to obtain U. Differentiate
    U in the two orthogonal coordinates, dividing by the respective
    scale factors before taking the norm. No atmospheric correction is made.

    References
    ----------
    NIMA (2000). TR8350.2, third edition, section 4, equations 4-3 to 4-6.

    Examples
    --------
    >>> from thegeodesy import u
    >>> normal = normal_field(0*u.deg, GRS80.b)
    >>> round(float(normal.gravity.magnitude), 9)
    9.780326772
    """
    angle, v = _pair(beta, axis)
    s = np.sin(angle)
    c = np.where(abs(angle) == np.pi / 2, 0, np.cos(angle))
    gravitational, potential, g = _confocal(s, c, v, field)
    return NormalField(gravitational * _POT, potential * _POT, g * _ACCEL)


def zonal_potential(latitude, radius, *, degree=8, field=GRS80, centrifugal=True):
    r"""Sum the external normal potential through a given even degree.

    Parameters
    ----------
    latitude, radius : pint.Quantity
        Geocentric latitude and distance from the centre. Supply a
        scalar or paired arrays, in angular and length units respectively.
        The radius must exceed the linear eccentricity.
    degree : int, default 8
        Maximum even degree, including zero for the monopole alone.
    field : LevelEllipsoid, default GRS80
        Normal field defining the expansion.
    centrifugal : bool, default True
        Add the centrifugal potential to the gravitational expansion.

    Returns
    -------
    pint.Quantity
        Potential in m²/s² using unnormalised Legendre polynomials.
        The gravitational part is
        :math:`-(GM/r)\sum_n J_{2n}(a/r)^{2n}P_{2n}(\sin\phi)`.
        Truncation error depends on radius, flattening and degree.
    """
    phi, r = _pair(latitude, radius)
    if (
        not isinstance(degree, Integral)
        or isinstance(degree, bool)
        or degree < 0
        or degree % 2
    ):
        raise ValueError("Expected a nonnegative even degree")
    if type(centrifugal) is not bool:
        raise TypeError("Specify a boolean centrifugal convention")
    a = float(field.a.magnitude)
    if np.any(r <= a * np.sqrt(field.e2)):
        raise ValueError("Radius must exceed the linear eccentricity")
    sine = np.sin(phi)
    terms = np.zeros(np.broadcast_shapes(phi.shape, r.shape))
    # Combine the small zonal and large radial powers before exponentiation.
    if field.e2:
        ratio = (a / r) ** 2
        for n in range(2, int(degree) + 1, 2):
            terms += (
                ratio
                * field._scaled_zonal(n // 2, ratio * field.e2)
                * eval_legendre(n, sine)
            )
    result = field._gm / r * (1 - terms)
    if centrifugal:
        result += 0.5 * (field._omega * r * np.cos(phi)) ** 2
    return result * _POT


# Historical surface formulae used by PyGeoid. Equatorial terms are mGal.
_FORMULAE = {
    "helmert": (978030, 0.005302, 0.000007),
    "helmert_14mGal": (978016, 0.005302, 0.000007),
    "1930": (978049, 0.0052884, 0.0000059),
    "1930_14mGal": (978035, 0.0052884, 0.0000059),
    "1967": (978031.8, 0.0053024, 0.0000059),
    "1980": (978032.7, 0.0053024, 0.0000058),
}


def clairaut_gravity(latitude, *, model):
    r"""Apply a conventional approximate latitude formula at the surface.

    Parameters
    ----------
    latitude : pint.Quantity
        Scalar or array of geodetic angles in [-90, 90] degrees.
    model : str or LevelEllipsoid
        Choose 'helmert', 'helmert_14mGal', '1930', '1930_14mGal',
        '1967', '1980', or derive the coefficients from a normal field.
        The adjusted variants subtract 14 mGal from equatorial gravity.

    Returns
    -------
    pint.Quantity
        Magnitude :math:`\gamma_e(1+\beta\sin^2\phi-\beta_1\sin^22\phi)`
        in m/s². The field approximation uses gravity flattening for
        :math:`\beta` and :math:`f(5m-f)/8` for :math:`\beta_1`.
    """
    phi = _latitude(latitude)
    if isinstance(model, LevelEllipsoid):
        f = model.surface.flattening
        g = float(model.equatorial_gravity.magnitude)
        beta = model.gravity_flattening
        beta1 = f * (5 * model.m - f) / 8
    else:
        if model not in _FORMULAE:
            raise ValueError("Unknown conventional surface formula")
        base, beta, beta1 = _FORMULAE[model]
        g = base * 1e-5
    return g * (1 + beta * np.sin(phi) ** 2 - beta1 * np.sin(2 * phi) ** 2) * _ACCEL
