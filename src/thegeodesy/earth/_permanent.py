"""Permanent degree-two tide in a spherical elastic approximation."""

from math import isfinite
from numbers import Real
from typing import NamedTuple

import numpy as np

from thegeodesy import u
from thegeodesy.conventions import tide_system
from thegeodesy.gravity import GRS80
from thegeodesy.gravity._normal import _ACCEL, _POT, _latitude, _values
from thegeodesy.gravity._simple import _coordinates, _potential
from thegeodesy.metrology import Quantity


def _scalar(value, unit):
    v = _values(value, unit)
    if v.ndim:
        raise ValueError("Expected a scalar parameter")
    return float(v)


def _factor(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("Supply a finite real response factor")
    return float(x)


def _scale(amplitude):
    # A'' times fully normalised P20, equivalent to A' times P2.
    a = -1.9444 if amplitude is None else np.sqrt(5) * _scalar(amplitude, _POT)
    return a / (2 * GRS80.a.m_as(u.m) ** 2)


def permanent_tide(sites, *, amplitude=None):
    r"""Evaluate the direct, permanent tide-generating potential on Earth.

    Parameters
    ----------
    sites : FieldSites
        Dated Earth-fixed sites with the z axis along the rotation axis.
    amplitude : pint.Quantity, optional
        Signed scalar A'' multiplying fully normalised P20 at the GRS80
        equatorial radius a. Default -1.9444/√5 m²/s².

    Returns
    -------
    ScalarDerivatives
        Potential in m²/s², Cartesian acceleration in m/s² and Hessian in
        s⁻². The model is static and includes signed position responses.
        Elastic deformation is excluded.

    Raises
    ------
    TypeError, ValueError
        For incompatible sites or amplitude.

    Notes
    -----
    Use :math:`V=A''\sqrt{5}(2z^2-x^2-y^2)/(2a^2)`. This is a regular
    degree-two solid harmonic, including on the axis. See Mäkinen (2021),
    The permanent tide and the International Height Reference Frame IHRF,
    Journal of Geodesy 95, 106.
    """
    x, y, z = _coordinates(sites, "Earth")
    c = _scale(amplitude) / u.s**2
    v = (2 * z * z - x * x - y * y) * c
    a = (-2 * x * c, -2 * y * c, 4 * z * c)
    d = Quantity.exact(np.full(len(sites.ids), -2.0) * c)
    zero = Quantity.exact(np.zeros(len(sites.ids)) / u.s**2)
    return _potential(sites, v, a, (d, zero, zero, d, zero, -2 * d))


def tide_c20(*, gm, reference_radius, amplitude, k20=0.30190):
    r"""Return the fully normalised zero-tide minus tide-free Earth C20.

    Parameters
    ----------
    gm : pint.Quantity
        Positive scalar gravitational parameter of the model in m³/s².
    reference_radius : pint.Quantity
        Positive expansion radius R in length units.
    amplitude : pint.Quantity
        Signed A'' in m²/s² at the GRS80 equatorial radius a, multiplying
        fully normalised P20. Use -1.9444/√5 m²/s² for the conventional
        amplitude.
    k20 : float, optional
        Positive zonal degree-two Love number, default 0.30190.

    Returns
    -------
    float
        Add :math:`k_{20} A'' R (R/a)^2 / GM` to the tide-free coefficient.
        Subtract for the reverse conversion. No coordinates are changed.

    Raises
    ------
    TypeError, ValueError
        For invalid units, shapes or model parameters.

    References
    ----------
    Mäkinen (2021), The permanent tide and the International Height
    Reference Frame IHRF, Journal of Geodesy 95, 106, equation (29c).
    """
    k = _factor(k20)
    mass = _scalar(gm, u.m**3 / u.s**2)
    r = _scalar(reference_radius, u.m)
    if k <= 0 or mass <= 0 or r <= 0:
        raise ValueError("Supply positive GM, radius and Love number")
    return float(k * _scalar(amplitude, _POT) * r / mass * (r / GRS80.a.m_as(u.m)) ** 2)


class TideCorrections(NamedTuple):
    """Additive target minus source corrections at the physical surface.

    Gravity is positive inward along the specified normal in m/s².
    Deformation potential is the indirect term alone in m²/s².
    Displacements are north and radial, in metres. Geoid and physical
    height changes are in metres. Tilt is the northward change of the
    downward plumb direction relative to the surface in radians.
    """

    gravity: u.Quantity
    deformation_potential: u.Quantity
    north: u.Quantity
    radial: u.Quantity
    geoid: u.Quantity
    physical_height: u.Quantity
    tilt: u.Quantity


def tide_corrections(
    latitude,
    radius,
    *,
    source,
    target,
    gravity,
    h2,
    k2,
    l2,
    amplitude=None,
    normal_latitude=None,
    gravimetric_factor=None,
):
    r"""Compute nominal surface changes between permanent tide conventions.

    Parameters
    ----------
    latitude, radius : pint.Quantity
        Geocentric latitude in [-90,90] degrees and positive geocentric
        radius. Pair matching arrays or supply scalars.
    source, target : {'tide-free', 'zero-tide', 'mean-tide'}
        Initial and final convention. Identical labels give zero changes.
    gravity : pint.Quantity
        Positive scalar surface gravity in acceleration units.
    h2, k2, l2 : float
        Real degree-two radial, potential and horizontal response factors.
        For example, choose h2=0.6078, k2=0.30190 and l2=0.0847 explicitly.
    amplitude : pint.Quantity, optional
        Signed fully normalised amplitude as in `permanent_tide`.
    normal_latitude : pint.Quantity, optional
        Geodetic latitude for projecting the gravity change along the
        inward ellipsoid normal. Omit for inward radial gravity.
    gravimetric_factor : float, optional
        Adopted radial gravity response. Defaults to 1 + h2 - 1.5 k2.

    Returns
    -------
    TideCorrections
        Target minus source terms to add once. The spherical surface
        approximation excludes station motion through a background
        field beyond the gravimetric factor and any time-varying tide.

    Raises
    ------
    TypeError, ValueError
        For invalid conventions, coordinates, gravity or response factors.

    Notes
    -----
    Let D and E be changes in inclusion of the direct and elastic terms.
    Mean tide includes both, zero tide includes E alone and tide-free
    includes neither. With V the direct potential, the geoid change is
    :math:`(D+kE)V/g`, radial displacement is :math:`hEV/g` and the
    physical height change is displacement minus geoid change. The
    north displacement is :math:`l E \partial_\phi V /g` and the north
    tilt is :math:`(D+(k-h)E)\partial_\phi V/(rg)`. Project the inward
    radial gravity with factor :math:`D+(\delta-1)E` and the north
    attraction with :math:`D+kE`. The latter includes the induced
    potential at the given angular position. The model omits horizontal
    station motion through the background and changes of the normal.
    The indirect potential kV applies at the surface only. Do not extrapolate
    this surface relation into space or apply it as a C20 conversion.

    References
    ----------
    Mäkinen (2021), The permanent tide and the International Height
    Reference Frame IHRF, Journal of Geodesy 95, 106.
    IERS Conventions (2010), Chapter 7, displacements of reference points.

    Examples
    --------
    >>> from thegeodesy import u
    >>> correction = tide_corrections(0*u.deg,6378137*u.m,source="tide-free",
    ...     target="mean-tide",gravity=10*u.m/u.s**2,h2=0.6,k2=0.3,l2=0.08)
    >>> round(float(correction.deformation_potential.magnitude),5)
    0.29166
    """
    systems = {"tide-free": (0, 0), "zero-tide": (0, 1), "mean-tide": (1, 1)}
    try:
        a, b = systems[tide_system(source)]
        c, d = systems[tide_system(target)]
    except KeyError as exc:
        raise ValueError("Unknown permanent tide system") from exc
    direct, elastic = c - a, d - b
    h2, k2, l2 = map(_factor, (h2, k2, l2))
    delta = (
        1 + h2 - 1.5 * k2 if gravimetric_factor is None else _factor(gravimetric_factor)
    )
    phi = _latitude(latitude)
    normal = phi if normal_latitude is None else _latitude(normal_latitude)
    r = _values(radius, u.m)
    g = _scalar(gravity, _ACCEL)
    if (
        g <= 0
        or np.any(r <= 0)
        or any(not x.size for x in (phi, normal, r))
        or len({x.shape for x in (phi, normal, r) if x.ndim}) > 1
    ):
        raise ValueError("Supply paired coordinates, positive radius and gravity")
    phi, normal, r = np.broadcast_arrays(phi, normal, r)
    scale = _scale(amplitude)
    s = np.sin(phi)
    cos = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
    v = scale * r**2 * (3 * s * s - 1)
    dphi = 6 * scale * r**2 * s * cos
    # The gravimetric factor describes the radial response. The
    # horizontal attraction follows the surface potential instead.
    angle = normal - phi
    inward = -(direct + (delta - 1) * elastic) * 2 * v / r * np.cos(angle)
    inward -= (direct + k2 * elastic) * dphi / r * np.sin(angle)
    geoid = (direct + k2 * elastic) * v / g
    radial = h2 * elastic * v / g
    return TideCorrections(
        inward * _ACCEL,
        k2 * elastic * v * _POT,
        l2 * elastic * dphi / g * u.m,
        radial * u.m,
        geoid * u.m,
        (radial - geoid) * u.m,
        (direct + (k2 - h2) * elastic) * dphi / (r * g) * u.rad,
    )
