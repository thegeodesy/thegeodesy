"""Nominal coordinates in a common body-fixed frame."""

from typing import NamedTuple

import erfa
import numpy as np

from thegeodesy import u

from ._position import Ellipsoid, _exact, _latitude, _normal_coordinates, _radii


class GeocentricCoordinates(NamedTuple):
    """Geocentric latitude, east longitude, radius and normal tilt (rad, rad, m, rad)."""

    latitude: u.Quantity
    longitude: u.Quantity
    radius: u.Quantity
    tilt: u.Quantity


class GeodeticCoordinates(NamedTuple):
    """Geodetic latitude, east longitude, height and normal tilt (rad, rad, m, rad)."""

    latitude: u.Quantity
    longitude: u.Quantity
    height: u.Quantity
    tilt: u.Quantity


def _coordinates(ellipsoid, latitude, longitude, length):
    if not isinstance(ellipsoid, Ellipsoid):
        raise TypeError("Specify an Ellipsoid")
    values = np.broadcast_arrays(
        _latitude(latitude), _exact(longitude, u.rad), _exact(length, u.m)
    )
    if not values[0].size:
        raise ValueError("Supply at least one point")
    return values


def _check_height(ellipsoid, height):
    if np.any(height <= -ellipsoid._radius * (1 - ellipsoid.flattening) ** 2):
        raise ValueError("Height outside the regular geodetic domain")


def geodetic_to_geocentric(latitude, longitude, height, *, ellipsoid):
    r"""Find the geocentric latitude, radius and tilt of the ellipsoid normal.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Geodetic latitude within ±90° and east longitude in angular units.
        The longitude fixes the meridian even at a pole.
    height : pint.Quantity
        Signed length along the outward normal from the ellipsoid.
        Require :math:`h > -a(1-f)^2` to exclude intersecting normals.
    ellipsoid : Ellipsoid
        Reference surface with equatorial radius :math:`a` and flattening
        :math:`f`. The frame and epoch do not change.

    Returns
    -------
    GeocentricCoordinates
        Geocentric latitude, unchanged longitude, radius in metres and
        tilt. Angles are in radians. Each result has the broadcast shape
        of the inputs, including scalar shape for a single point.

    Raises
    ------
    TypeError, ValueError
        For invalid units, surface, coordinates or shapes. Inputs must be
        finite, real, unmasked and non-empty.

    Notes
    -----
    Axial symmetry lets us use the zero meridian in ERFA [1]_. With
    geodetic latitude :math:`\phi` and prime vertical radius :math:`N`,
    the distances from the polar axis and equatorial plane are
    :math:`\rho=(N+h)\cos\phi` and :math:`z=(N(1-f)^2+h)\sin\phi`.
    Thus :math:`r=\sqrt{\rho^2+z^2}` and geocentric latitude is
    :math:`\psi=\operatorname{atan2}(z,\rho)`. The signed tilt
    :math:`\phi-\psi` is positive for a normal north of the radial direction.

    References
    ----------
    .. [1] ERFA (2023), eraGd2gce, geocentric vector.
       https://github.com/liberfa/erfa/blob/master/src/gd2gce.c

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, geodetic_to_geocentric
    >>> earth = Ellipsoid("WGS84", "Earth", 6378137*u.m, 1/298.257223563)
    >>> site = geodetic_to_geocentric(45*u.deg, 0*u.deg, 0*u.m, ellipsoid=earth)
    >>> round(float(site.tilt.m_as(u.deg)), 5)
    0.19242
    """
    phi, lon, h = _coordinates(ellipsoid, latitude, longitude, height)
    _check_height(ellipsoid, h)
    a, f = ellipsoid._radius, ellipsoid.flattening

    if f == 0:
        psi, radius = phi, a + h
    else:
        xyz = erfa.gd2gce(a, f, 0, phi, h)
        rho, z = xyz[..., 0], xyz[..., 2]
        # cos(π/2) in floating point would leave a spurious horizontal
        # component, particularly on a strongly flattened ellipsoid.
        pole = abs(phi) == np.pi / 2
        psi = np.where(pole, phi, np.arctan2(z, rho))
        radius = np.where(pole, a * (1 - f) + h, np.hypot(rho, z))
    if not np.isfinite(radius).all():
        raise ValueError("Radius outside the numerical domain")
    return GeocentricCoordinates(
        psi * u.rad, lon * u.rad, radius * u.m, (phi - psi) * u.rad
    )


def _inverse(ellipsoid, psi, radius):
    """Recover the surface normal away from the axis in the zero meridian."""
    a, f = ellipsoid._radius, ellipsoid.flattening
    xyz = np.stack(
        (radius * np.cos(psi), np.zeros_like(radius), radius * np.sin(psi)), axis=-1
    )
    # Match Position's round-off budget separately for each point.
    tol = 16 * np.finfo(float).eps * np.maximum(a, np.max(abs(xyz), axis=-1))

    def reproduces(phi, h):
        back = erfa.gd2gce(a, f, 0, phi, h)
        return (abs(phi) <= np.pi / 2) & (np.max(abs(xyz - back), axis=-1) <= tol)

    if ellipsoid.eccentricity_squared >= 1:
        # Rounding can erase the polar axis in ERFA's 1 - e². The
        # bracketed solver only needs the forward transform, using (1 - f)².
        phi, h = np.empty_like(psi), np.empty_like(radius)
        failed = np.arange(radius.size)
    else:
        _, phi, h = erfa.gc2gde(a, f, xyz)
        failed = np.flatnonzero(~reproduces(phi, h))
    for i in failed:
        _, p, height = _normal_coordinates(ellipsoid, xyz[i])
        _check_height(ellipsoid, height)
        # At a large meridian radius, even one step in latitude can
        # exceed the residual budget. Resolve the remaining displacement
        # along north using the meridian scale M + h.
        dx, _, dz = xyz[i] - erfa.gd2gce(a, f, 0, p, height)
        if max(abs(dx), abs(dz)) > tol[i]:
            m, _ = _radii(ellipsoid, p)
            p += (dz * np.cos(p) - dx * np.sin(p)) / (m + height)
        phi[i], h[i] = p, height
    if failed.size and not reproduces(phi, h).all():
        raise ValueError("Geodetic inverse failed to converge")
    return phi, h


def geocentric_to_geodetic(latitude, longitude, radius, *, ellipsoid):
    r"""Find the geodetic latitude, ellipsoidal height and tilt of the normal.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Geocentric latitude within ±90° and east longitude in angular units.
        The longitude fixes the meridian even at a pole.
    radius : pint.Quantity
        Positive length from the centre of the ellipsoid.
    ellipsoid : Ellipsoid
        Reference surface in the same frame. No coordinate epoch is required.

    Returns
    -------
    GeodeticCoordinates
        Geodetic latitude, unchanged longitude, ellipsoidal height in metres
        and geodetic minus geocentric latitude. Angles are in radians.
        Each result has the broadcast shape of the inputs.

    Raises
    ------
    TypeError, ValueError
        For invalid units, surface, coordinates or shapes, failure to
        reproduce the input position or height :math:`h \le -a(1-f)^2`.
        Inputs must be finite, real, unmasked and non-empty.

    Notes
    -----
    ERFA [1]_ uses Fukushima's method [2]_ for the initial estimate.
    At high altitude or large flattening the Cartesian residual can
    exceed round-off. As in ``Position.geodetic``, solve for the latitude
    where displacement from the surface has zero north component. Project
    it onto the outward normal to obtain height. If needed, divide the
    remaining north residual by the meridian radius of curvature plus
    height for a final latitude correction. Check the Cartesian residual
    again before accepting the result.

    For tilt :math:`\delta`, a vector with geocentric north and outward
    components :math:`v_N,v_r` has geodetic north component
    :math:`v_N\cos\delta - v_r\sin\delta`. East is unchanged.

    References
    ----------
    .. [1] ERFA (2021), eraGc2gde, note 1 and Cartesian conversion.
       https://github.com/liberfa/erfa/blob/master/src/gc2gde.c
    .. [2] Fukushima, T. (2006). Transformation from Cartesian to
       Geodetic Coordinates Accelerated by Halley's Method.
       Journal of Geodesy 79, 689-693. https://doi.org/10.1007/s00190-006-0023-2

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, geocentric_to_geodetic
    >>> globe = Ellipsoid("sphere", "Mars", 3390*u.km, 0)
    >>> sites = geocentric_to_geodetic(
    ...     [15, 30]*u.deg, 10*u.deg, [3391, 3392]*u.km, ellipsoid=globe)
    >>> sites.height.m_as(u.m).tolist()
    [1000.0, 2000.0]
    """
    psi, lon, r = _coordinates(ellipsoid, latitude, longitude, radius)
    if np.any(r <= 0):
        raise ValueError("Expected positive radius")

    # Radial and normal directions coincide on a sphere, the equator
    # and the polar axis. Handle these directly, including the chosen
    # meridian at a pole and the lower height limit at the equator.
    a, f = ellipsoid._radius, ellipsoid.flattening
    phi = psi.copy()
    pole = abs(psi) == np.pi / 2
    h = np.asarray(r - np.where(pole, a * (1 - f), a))
    inclined = (psi != 0) & ~pole
    if f and inclined.any():
        phi[inclined], h[inclined] = _inverse(ellipsoid, psi[inclined], r[inclined])
    _check_height(ellipsoid, h)
    return GeodeticCoordinates(phi * u.rad, lon * u.rad, h * u.m, (phi - psi) * u.rad)
