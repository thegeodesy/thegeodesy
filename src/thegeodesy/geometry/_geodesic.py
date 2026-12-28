"""Surface geodesics using the Karney algorithms implemented in PROJ."""

from typing import NamedTuple

import numpy as np
from pyproj import Geod

from thegeodesy import u

from ._position import _exact, _latitude
from ._surface import _paired, _surface


class GeodesicInverse(NamedTuple):
    """Shortest distance (m) and initial and return bearings (rad)."""

    distance: u.Quantity
    azimuth: u.Quantity
    back_azimuth: u.Quantity


class GeodesicDirect(NamedTuple):
    """Geodetic latitude, east longitude and return bearing, in radians."""

    latitude: u.Quantity
    longitude: u.Quantity
    back_azimuth: u.Quantity


def _solver(ellipsoid):
    _surface(ellipsoid)
    if ellipsoid.flattening >= 0.02:
        raise ValueError("Geodesics require flattening below 1/50")
    return Geod(a=ellipsoid._radius, f=ellipsoid.flattening)


def _latitude_degrees(value):
    phi = _latitude(value)
    # Preserve small differences in input degrees near the poles.
    return np.where(abs(phi) == np.pi / 2, np.copysign(90.0, phi), _exact(value, u.deg))


def _pairs(lat1, lon1, lat2, lon2, pairing):
    a, b = _paired(_latitude_degrees(lat1), _exact(lon1, u.deg))
    c, d = _paired(_latitude_degrees(lat2), _exact(lon2, u.deg))
    if pairing == "paired":
        return _paired(b, a, d, c)
    if pairing != "cross" or a.ndim != 1 or c.ndim != 1:
        raise ValueError("Use paired inputs or cross two vectors")
    return np.broadcast_arrays(b[:, None], a[:, None], d[None, :], c[None, :])


def _solve(method, args):
    shape = args[0].shape
    if not args[0].size:
        raise ValueError("Supply at least one point")
    # Some pyproj versions attempt scalar conversion of singleton arrays.
    inputs = [a.item() if a.size == 1 else a.ravel() for a in args]
    result = tuple(
        np.asarray(x).reshape(shape) for x in method(*inputs, return_back_azimuth=True)
    )
    if not all(np.isfinite(x).all() for x in result):
        raise ValueError("Geodesic calculation outside the numerical domain")
    return result


def inverse_geodesic(lat1, lon1, lat2, lon2, *, ellipsoid, pairing="paired"):
    """Find the shortest surface distance and bearings between two points.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : pint.Quantity
        Exact geodetic latitudes within ±90° and east longitudes, in
        angular units. At a pole the longitude fixes the meridian.
    ellipsoid : Ellipsoid
        Sphere or oblate reference surface with flattening below 1/50.
    pairing : {'paired', 'cross'}, optional
        Match equal shapes with scalar expansion by default. Use 'cross'
        for all pairs of two point vectors of lengths m and n.

    Returns
    -------
    GeodesicInverse
        Distance in metres and azimuths in radians clockwise from north.
        The back azimuth points from the end towards the start. Both
        bearings are NaN for zero computed distance. For multiple shortest
        paths, including antipodes, return the solution chosen by PROJ.
        Crossed results have shape (m, n).

    Raises
    ------
    TypeError, ValueError
        For invalid angles, incompatible shapes or unsupported surfaces.

    Notes
    -----
    Uses PROJ via pyproj. See Karney (2013), Algorithms for geodesics,
    doi:10.1007/s00190-012-0578-z. The flattening limit follows PROJ's
    round-off accuracy range for the geodesic series.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> sphere=Ellipsoid("unit","test",1*u.m,0)
    >>> path=inverse_geodesic(0*u.deg,0*u.deg,0*u.deg,90*u.deg,ellipsoid=sphere)
    >>> float(path.back_azimuth.m_as(u.deg))
    -90.0
    """
    args = _pairs(lat1, lon1, lat2, lon2, pairing)
    az, back, distance = _solve(_solver(ellipsoid).inv, args)
    return GeodesicInverse(
        distance * u.m,
        np.where(distance == 0, np.nan, np.deg2rad(az)) * u.rad,
        np.where(distance == 0, np.nan, np.deg2rad(back)) * u.rad,
    )


def direct_geodesic(latitude, longitude, azimuth, distance, *, ellipsoid):
    """Follow a surface geodesic for a given non-negative distance.

    Parameters
    ----------
    latitude, longitude, azimuth : pint.Quantity
        Exact geodetic latitude within ±90°, east longitude and initial
        bearing clockwise from north, with angle units. Longitude defines
        the meridian at a pole.
    distance : pint.Quantity
        Exact non-negative length. Longer paths can continue beyond
        the shortest geodesic.
    ellipsoid : Ellipsoid
        Reference surface as for inverse_geodesic.

    Returns
    -------
    GeodesicDirect
        Endpoint angles in radians, longitude within ±π and bearing
        pointing backwards along the path. Equal shapes and scalar
        expansion are supported. At zero distance the supplied direction
        still specifies the tangent.

    Raises
    ------
    TypeError, ValueError
        For invalid quantities, incompatible shapes or unsupported surfaces.
    """
    args = _paired(
        _exact(longitude, u.deg),
        _latitude_degrees(latitude),
        _exact(azimuth, u.deg),
        _exact(distance, u.m),
    )
    if np.any(args[-1] < 0):
        raise ValueError("Supply a non-negative distance")
    lon, lat, back = _solve(_solver(ellipsoid).fwd, args)
    return GeodesicDirect(*(np.deg2rad(x) * u.rad for x in (lat, lon, back)))


def spherical_distance(lat1, lon1, lat2, lon2, *, pairing="paired"):
    """Return the central angle in radians on a sphere.

    Supply exact angular latitudes and longitudes, paired or crossed
    as for inverse_geodesic. Use the shortest arc on a unit sphere.
    The angle lies in [0, π], including at coincident and antipodal sites.
    """
    args = _pairs(lat1, lon1, lat2, lon2, pairing)
    return _solve(Geod(a=1, f=0).inv, args)[2] * u.rad
