"""Traversal and interpolation of shortest surface geodesics."""

from dataclasses import dataclass
from numbers import Integral
from typing import NamedTuple

import numpy as np

from thegeodesy import u

from ._geodesic import (
    GeodesicInverse,
    _latitude_degrees,
    direct_geodesic,
    inverse_geodesic,
)
from ._position import Ellipsoid, _exact


class PathSamples(NamedTuple):
    """Distances from the start (m), geodetic latitudes and east longitudes (rad)."""

    distance: u.Quantity
    latitude: u.Quantity
    longitude: u.Quantity


def _frozen(values):
    return np.frombuffer(np.asarray(values, dtype=float).tobytes(), dtype=float)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class GeodesicPath:
    """Join ordered vertices by shortest geodesics on one surface.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Exact paired vectors of geodetic latitude and east longitude.
        Supply at least two vertices, with angular units. Repeated points
        remain in the traversal.
    ellipsoid : Ellipsoid
        Surface with flattening below 1/50.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, incompatible shapes, an unsupported surface
        or cumulative lengths that lose a nonzero leg to rounding.

    Notes
    -----
    Each leg follows the solution of inverse_geodesic, including its
    choice of path for antipodes. Insert a waypoint to choose a particular
    branch. Distances exclude height, slope and coordinate uncertainty.

    Examples
    --------
    >>> earth=Ellipsoid("sphere","Earth",6371*u.km,0)
    >>> path=GeodesicPath([0,0,1]*u.deg,[0,2,2]*u.deg,ellipsoid=earth)
    >>> path.subdivide(1).longitude.m_as(u.deg).round(6).tolist()
    [0.0, 1.0, 2.0, 2.0, 2.0]
    """

    ellipsoid: Ellipsoid
    _lat: np.ndarray
    _lon: np.ndarray
    _legs: tuple[np.ndarray, ...]
    _distance: np.ndarray

    def __init__(self, latitude, longitude, *, ellipsoid):
        lat = _latitude_degrees(latitude)
        lon = _exact(longitude, u.deg)
        if lat.ndim != 1 or lat.size < 2 or lon.shape != lat.shape:
            raise ValueError("Supply two or more paired vertices")
        lon = np.fmod(lon, 360.0)
        lon = np.where(abs(lon) > 180, lon - np.copysign(360.0, lon), lon)
        legs = inverse_geodesic(
            lat[:-1] * u.deg,
            lon[:-1] * u.deg,
            lat[1:] * u.deg,
            lon[1:] * u.deg,
            ellipsoid=ellipsoid,
        )
        distance = np.cumsum(np.r_[0.0, legs.distance.magnitude])
        if not np.isfinite(distance).all() or np.any(
            (np.diff(distance) == 0) & (legs.distance.magnitude > 0)
        ):
            raise ValueError("Insufficient precision for cumulative distances")
        object.__setattr__(self, "ellipsoid", ellipsoid)
        object.__setattr__(self, "_lat", _frozen(lat))
        object.__setattr__(self, "_lon", _frozen(lon))
        object.__setattr__(self, "_legs", tuple(_frozen(x.magnitude) for x in legs))
        object.__setattr__(self, "_distance", _frozen(distance))

    @property
    def legs(self):
        """Return ordered distances and initial and back azimuths as GeodesicInverse."""
        d, az, back = self._legs
        return GeodesicInverse(d * u.m, az * u.rad, back * u.rad)

    @property
    def cumulative_distance(self):
        """Return the distance in metres at each vertex, starting at zero."""
        return self._distance * u.m

    @property
    def length(self):
        """Return total surface length in metres."""
        return self._distance[-1] * u.m

    def sample(self, distance):
        """Interpolate at specified distances along the route.

        Parameters
        ----------
        distance : pint.Quantity
            Exact scalar or nonempty array of lengths in [0, length].
            Preserve the order, shape and repeated requests.

        Returns
        -------
        PathSamples
            Positions with longitudes within ±π. At a vertex, retain
            the prescribed meridian of the last visit at that distance.

        Raises
        ------
        TypeError, ValueError
            For empty, invalid or out-of-range distances.
        """
        d = _exact(distance, u.m)
        # Compare vertices in the requested units. Converting a vertex
        # to kilometres and back may put it on the wrong polar meridian.
        vertices = self.cumulative_distance.m_as(distance.units)
        k = np.searchsorted(vertices, distance.magnitude, side="right") - 1
        d = np.where(distance.magnitude == vertices[k], self._distance[k], d)
        if not d.size or np.any(d < 0) or np.any(d > self._distance[-1]):
            raise ValueError("Supply distances within the path")
        # The last vertex at a given distance precedes a positive leg,
        # unless it is already the endpoint.
        i = np.searchsorted(self._distance, d.ravel(), side="right") - 1
        return self._evaluate(d, i, d.ravel() - self._distance[i])

    def _evaluate(self, d, i, step):
        lat = np.deg2rad(self._lat[i])
        lon = np.deg2rad(self._lon[i])
        inside = step > 0
        if inside.any():
            j = i[inside]
            pt = direct_geodesic(
                self._lat[j] * u.deg,
                self._lon[j] * u.deg,
                self._legs[1][j] * u.rad,
                step[inside] * u.m,
                ellipsoid=self.ellipsoid,
            )
            lat[inside] = pt.latitude.magnitude
            lon[inside] = pt.longitude.magnitude
        return PathSamples(
            d * u.m, lat.reshape(d.shape) * u.rad, lon.reshape(d.shape) * u.rad
        )

    def subdivide(self, count):
        """Insert count equally spaced interior points per leg.

        Supply a non-negative integer. Return PathSamples including every
        original vertex once in traversal order, even for zero-length legs.
        For repeated polar points use the departure meridian within the leg.
        """
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError("Supply a non-negative integer count")
        stride = int(count) + 1
        i = np.repeat(np.arange(self._lat.size - 1), stride)
        step = (self._legs[0][:, None] * (np.arange(stride) / stride)).ravel()
        d = np.r_[self._distance[i] + step, self._distance[-1]]
        return self._evaluate(d, np.r_[i, self._lat.size - 1], np.r_[step, 0.0])
