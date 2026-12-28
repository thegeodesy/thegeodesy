"""Normal gravity on an ellipsoidal normal and its local sensitivities."""

import numpy as np

from thegeodesy.metrology import Quantity, propagate, u
from thegeodesy.metrology._quantity import _elementwise

from ._level import GRS80
from ._normal import _ACCEL, _confocal, _latitude, _surface, _values


def _inputs(lat, height, field, law):
    if not isinstance(law, str) or law not in (
        "closed",
        "latitude",
        "equator",
        "linear",
    ):
        raise ValueError("Specify a supported normal gravity law")
    phi = _latitude(lat)
    h = _values(height, u.m)
    if phi.ndim and h.ndim and phi.shape != h.shape:
        raise ValueError("Expected paired coordinates of matching shape or a scalar")
    if np.any(h <= -float(field.a.magnitude) * (1 - field.e2)):
        raise ValueError("Height outside the regular geodetic domain")
    return phi, h


def _closed(phi, h, field):
    a = float(field.a.magnitude)
    if field.e2 == 0:
        # Retain exact independence of latitude, including unknown errors.
        return np.broadcast_to(
            field._gm / (a + h) ** 2, np.broadcast_shapes(phi.shape, h.shape)
        )
    s, c = np.sin(phi), np.cos(phi)
    n = a / np.sqrt(1 - field.e2 * s * s)
    x = (n + h) * c
    z = (n * (1 - field.e2) + h) * s

    # Solve x²/(v²+E²) + z²/v² = 1 for the positive confocal axis.
    e2 = field.e2 * a * a
    d = x * x + z * z - e2
    if np.any((d.real <= 0) & (z.real == 0)):
        raise ValueError("Normal gravity is singular on the focal disc")
    root = np.sqrt(d * d + 4 * e2 * z * z)
    if np.any(d.real < 0):
        # Rationalise the smaller difference inside the focal radius.
        axis2 = np.where(
            d.real < 0,
            2 * e2 * z * z / np.where(d.real < 0, root - d, 1),
            (d + root) / 2,
        )
    else:
        axis2 = (d + root) / 2
    v = np.sqrt(axis2)
    return _confocal(z / v, x / np.sqrt(axis2 + e2), v, field)[2]


def _evaluate(phi, h, field, law):
    if law == "closed":
        return _closed(phi, h, field)
    g = _surface(phi, field)
    if law == "linear":
        return g - 3.086e-6 * h
    f, m = field.surface.flattening, field.m
    s = np.sin(phi) ** 2
    r = h / float(field.a.magnitude)
    if law == "latitude":
        return g * (1 - 2 * (1 + f + m - 2 * f * s) * r + 3 * r * r)
    return g + field.equatorial_gravity.magnitude * (
        -2 * (1 + f + m + (-3 * f + 2.5 * m) * s) * r + 3 * r * r
    )


def _partial(phi, h, field, law, *, vertical):
    # Each row is independent. A single complex perturbation evaluates
    # the diagonal of the Jacobian without differencing nearby gravities.
    step = 1e-15
    if vertical:
        h = h + 1j * step
    else:
        phi = phi + 1j * step
    value = _evaluate(phi, h, field, law).imag / step
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite normal gravity derivative")
    if not vertical:
        value = np.where((abs(phi.real) == np.pi / 2) | (phi.real == 0), 0.0, value)
    return value


def normal_gravity(latitude, *, ellipsoidal_height, field=GRS80, law="closed"):
    r"""Evaluate normal gravity at geodetic latitude and signed ellipsoidal height.

    Parameters
    ----------
    latitude : pint.Quantity or Quantity
        Geodetic angle within [-90, 90] degrees.
    ellipsoidal_height : pint.Quantity or Quantity
        Signed distance along the outward normal of the field ellipsoid.
        Pair equal shapes or supply a scalar for either argument. Resolve
        the vertical reference before supplying lengths.
    field : LevelEllipsoid, default GRS80
        Fixed normal field.
    law : {'closed', 'latitude', 'equator', 'linear'}, default 'closed'
        Closed gradient magnitude, either of two second-order expansions
        or the historical constant gradient. Choose explicitly for replay.

    Returns
    -------
    pint.Quantity or Quantity
        Gravity magnitude in m/s². If either input is a metrology Quantity,
        return a Quantity for a scalar or paired vector. Propagate signed
        responses to first order using complex-step partial derivatives
        at the nominal coordinates. Plain inputs are exact.

    Raises
    ------
    ValueError
        For invalid coordinates, pairing, units or method.

    Notes
    -----
    The closed model evaluates the confocal field through the point.
    Below the surface it is a mathematical continuation. The remaining
    laws are near-surface Earth approximations. For :math:`r=h/a`,
    :math:`s=\sin^2\phi` and surface gravity :math:`\gamma_0`,

    .. math::

       \gamma_{\rm latitude}&=\gamma_0[1-2(1+f+m-2fs)r+3r^2],\\
       \gamma_{\rm equator}&=\gamma_0+\gamma_e
       [-2(1+f+m+(-3f+5m/2)s)r+3r^2].

    The linear law subtracts 0.3086 mGal per metre from surface gravity.
    The expressions specify gravity at height. A reduction back to the
    surface uses the opposite difference.

    References
    ----------
    NIMA (2000). TR8350.2, third edition, equation 4-3 (latitude form).
    Hinze et al. (2005). New standards for reducing gravity data.
    https://doi.org/10.1190/1.1988183
    Squire, W. and Trapp, G. (1998). Using complex variables to estimate
    derivatives of real functions. https://doi.org/10.1137/S003614459631241X

    Examples
    --------
    >>> from thegeodesy import u
    >>> g = normal_gravity(38*u.deg, ellipsoidal_height=6*u.km)
    >>> round(float(g.m_as(u.mGal)), 5)
    978143.89151
    """
    height = ellipsoidal_height
    lat = latitude.nominal if isinstance(latitude, Quantity) else latitude
    z = height.nominal if isinstance(height, Quantity) else height
    phi, h = _inputs(lat, z, field, law)
    nominal = _evaluate(phi, h, field, law) * _ACCEL
    if not np.isfinite(nominal.magnitude).all():
        raise ValueError("Nonfinite normal gravity")
    if not isinstance(latitude, Quantity) and not isinstance(height, Quantity):
        return nominal
    if nominal.ndim > 1 or not nominal.size:
        raise ValueError("Propagate a scalar or nonempty vector")
    paths = []
    for q, unit, vertical in ((latitude, u.rad, False), (height, u.m, True)):
        if isinstance(q, Quantity):
            derivative = _partial(phi, h, field, law, vertical=vertical)
            paths.append(_elementwise(q.to(unit), derivative, nominal.size))
    return propagate(nominal, *paths)


def vertical_gradient(
    latitude, *, ellipsoidal_height=0 * u.m, field=GRS80, law="closed"
):
    r"""Return the upward derivative of gravity at fixed geodetic latitude.

    Parameters
    ----------
    latitude : pint.Quantity
        Scalar or array of geodetic angles in [-90, 90] degrees.
    ellipsoidal_height : pint.Quantity, default 0 m
        Signed length along the normal. Supply a scalar or paired values.
    field, law
        Level ellipsoid and law as in `normal_gravity`.

    Returns
    -------
    pint.Quantity
        :math:`\partial\gamma/\partial h` in s⁻². Negative near Earth's
        surface. Uses the same complex-step derivative as propagation.

    Examples
    --------
    >>> from thegeodesy import u
    >>> round(float(vertical_gradient(45*u.deg).m_as(u.mGal/u.m)), 5)
    -0.30856
    """
    phi, h = _inputs(latitude, ellipsoidal_height, field, law)
    return _partial(phi, h, field, law, vertical=True) / u.s**2
