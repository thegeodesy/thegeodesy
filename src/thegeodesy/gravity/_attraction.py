"""Attraction of a uniform plane layer or spherical shell sector."""

import numpy as np

from thegeodesy import u

from ._harmonics import _constant
from ._normal import _ACCEL, _values


def _gravitational_constant(value):
    return _constant(value, u.m**3 / (u.kg * u.s**2))


def _layer(height, density_contrast, gravitational_constant):
    h = _values(height, u.m)
    density = _values(density_contrast, u.kg / u.m**3)
    if not h.size or not density.size:
        raise ValueError("Supply non-empty heights and density contrasts")
    return h, density * _gravitational_constant(gravitational_constant) * (2 * np.pi)


def slab_attraction(height, *, density_contrast, gravitational_constant):
    r"""Return the downward attraction of an infinite slab at one face.

    Parameters
    ----------
    height : pint.Quantity
        Height of the observer above the opposite face in length units.
        A negative height places the slab above the observer.
    density_contrast : pint.Quantity
        Uniform signed mass density relative to the surroundings, in
        kg/m³ or equivalent units.
    gravitational_constant : pint.Quantity
        Positive scalar Newtonian constant in m³/(kg s²) or equivalent units.

    Returns
    -------
    pint.Quantity
        Downward acceleration in m/s² with the broadcast shape of the
        height and density contrast. No reduction sign is applied.

    Raises
    ------
    TypeError, ValueError
        For missing or incompatible units, empty, masked or non-finite
        values, incompatible shapes or an invalid gravitational constant.
    FloatingPointError
        If the evaluation overflows or underflows.

    Notes
    -----
    Each horizontal sheet of thickness :math:`dz` contributes
    :math:`2\pi G\rho\,dz` towards the sheet. Integrating over the slab
    of signed height :math:`h` gives the Bouguer attraction [1]_

    .. math::

        g = 2\pi G\rho h.

    References
    ----------
    .. [1] LaFehr, T. R. (1991). An exact solution for the gravity
       curvature (Bullard B) correction. Geophysics 56, p. 1180,
       text after equation (1). https://doi.org/10.1190/1.1443138

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import constants
    >>> from thegeodesy.gravity import slab_attraction
    >>> g = slab_attraction(2*u.km, density_contrast=2.67*u.g/u.cm**3,
    ...                     gravitational_constant=constants.G)
    >>> round(float(g.m_as(u.mGal)), 6)
    223.937512
    """
    with np.errstate(all="raise"):
        h, scale = _layer(height, density_contrast, gravitational_constant)
        return scale * h * _ACCEL


def _cap_length(h, radius, angle):
    """Integrate the inward component per unit scale for non-zero arcs."""
    r = radius + h
    sign = np.sign(h)
    q = abs(h) / r
    ratio = radius / r
    c = np.cos(angle)
    s = np.sin(angle / 2)
    chord = 2 * s

    # At the observer's radius w0 = 2s(1 ± s). Retain the small field
    # on the inside of an almost complete shell by rationalising 1 - s.
    complement = np.where(angle == np.pi, 0, np.cos(angle / 2) ** 2 / (1 + s))
    w0 = chord * np.where(sign < 0, complement, 1 + s)
    v0 = chord * np.where(sign < 0, 1 + s, complement)
    k = w0 * v0

    # At the reference radius d is the dimensionless distance to the rim.
    # Difference the endpoints analytically, since w0 and w1 can round
    # to the same number for a thin layer.
    d = np.hypot(q, chord * np.sqrt(ratio))
    span = d + q + chord
    w1 = w0 * (1 - 2 * q / span)
    v1 = d + q - sign * chord * s

    # Integrate t(w)² term by term. Use v = k/w at both endpoints
    # and rationalise d - q for log(w0/w1) on a narrow cap.
    polynomial = (
        c**2
        - k / 2
        + sign * c * (w0 + w1) / 2
        + (w0**2 + w0 * w1 + w1**2) / 12
        + v0 * v1 / 4
    )
    log_ratio = np.log1p(2 * q / (chord * (1 + chord * ratio / (d + q))))
    return h * (2 * w0 / span) * polynomial - r * c * k * log_ratio


def spherical_cap_attraction(
    height,
    *,
    density_contrast,
    gravitational_constant,
    reference_radius,
    arc_length,
    negative_height="inner",
):
    r"""Return the inward attraction on the axis of a spherical shell sector.

    Parameters
    ----------
    height : pint.Quantity
        Signed radial height :math:`h` of the observer above the reference
        sphere. The sector fills the interval between the two radii.
    density_contrast : pint.Quantity
        Uniform signed mass density relative to the surroundings, in
        kg/m³ or equivalent units.
    gravitational_constant : pint.Quantity
        Positive scalar Newtonian constant in m³/(kg s²) or equivalent units.
    reference_radius : pint.Quantity
        Positive radius :math:`a` of the reference sphere in length units.
        The observer's radius :math:`R=a+h` must also be positive.
    arc_length : pint.Quantity
        Surface distance :math:`S` from the axis to the rim on the
        reference sphere, from zero to :math:`\pi a`. Distances within
        one floating-point spacing of this upper bound in metres denote
        a complete shell, allowing for unit conversion.
    negative_height : {'inner', 'continuation'}, default 'inner'
        For negative heights, evaluate the physical field on the inner
        face or formally continue the outer-face formula [1]_.

    Returns
    -------
    pint.Quantity
        Inward acceleration in m/s² with the broadcast shape of the
        physical inputs. No reduction sign is applied.

    Raises
    ------
    TypeError, ValueError
        For missing or incompatible units, empty, masked or non-finite
        values, incompatible shapes or parameters outside their domains.
    FloatingPointError
        If the evaluation overflows or underflows.

    Notes
    -----
    For positive heights this is LaFehr's cap [1]_, with angular radius
    :math:`\alpha=S/a`. The difference from the slab attraction is
    Bullard B. To retain precision for thin layers and narrow caps,
    integrate Newton's law in spherical coordinates. Write
    :math:`t=r/R` for source radius :math:`r` relative to the observer,
    :math:`c=\cos\alpha` and :math:`\sigma=\mathrm{sign}(h)`. Integration
    over azimuth and polar angle gives

    .. math::

        \frac{g}{2\pi G\rho R}
        = \int_{a/R}^1 t^2 \left(1+
          \frac{\sigma(t-c)}{\sqrt{1-2tc+t^2}}\right)\,dt.

    Substituting :math:`w=\sqrt{1-2tc+t^2}+\sigma(t-c)` reduces this to
    :math:`\sigma\int t(w)^2\,dw` between the corresponding limits,
    where :math:`t(w)=c+\sigma(w-\sin^2\alpha/w)/2`.

    At zero arc the physical field vanishes. For :math:`h<0` and
    positive contrast, it points outwards for a partial cap and vanishes
    for a complete shell. The continuation keeps the positive-height
    integrand, giving :math:`4\pi G\rho(R^3-a^3)/(3R^2)-g`. It reproduces
    the formal extension of equation (A-1) [1]_ and is non-zero even
    at zero arc when :math:`h<0` and :math:`\rho\ne 0`.

    References
    ----------
    .. [1] LaFehr, T. R. (1991). An exact solution for the gravity
       curvature (Bullard B) correction. Geophysics 56, pp. 1179-1184,
       figure A-1 and equation (A-1). https://doi.org/10.1190/1.1443138

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import constants
    >>> from thegeodesy.gravity import slab_attraction, spherical_cap_attraction
    >>> layer = dict(density_contrast=2670*u.kg/u.m**3,
    ...              gravitational_constant=constants.G)
    >>> cap = spherical_cap_attraction(2*u.km, **layer,
    ...     reference_radius=6371*u.km, arc_length=166.735*u.km)
    >>> bullard_b = cap - slab_attraction(2*u.km, **layer)
    >>> round(float(bullard_b.m_as(u.mGal)), 6)
    1.516992
    """
    if not isinstance(negative_height, str) or negative_height not in (
        "inner",
        "continuation",
    ):
        raise ValueError("Choose 'inner' or 'continuation' for negative heights")

    with np.errstate(all="raise"):
        h, scale = _layer(height, density_contrast, gravitational_constant)
        radius = _values(reference_radius, u.m)
        arc = _values(arc_length, u.m)
        if not radius.size or np.any(radius <= 0) or np.any(radius + h <= 0):
            raise ValueError("Supply positive reference and observation radii")
        half = np.pi * radius
        if not arc.size or np.any(arc < 0) or np.any(arc > np.nextafter(half, np.inf)):
            raise ValueError("Supply arc lengths from zero to half the circumference")

        angle = np.where(arc >= np.nextafter(half, 0), np.pi, arc / radius)
        h, radius, angle = np.broadcast_arrays(h, radius, angle)
        length = np.zeros_like(h)
        active = (angle > 0) & (h != 0)
        length[active] = _cap_length(h[active], radius[active], angle[active])

        if negative_height == "continuation":
            below = h < 0
            ratio = radius[below] / (radius[below] + h[below])
            shell = (2 / 3) * h[below] * (1 + ratio + ratio**2)
            length[below] = shell - length[below]
        return scale * length * _ACCEL
