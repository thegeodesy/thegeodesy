"""Physical locations, directed endpoints, paths and geodetic cell bounds."""

from collections.abc import Mapping, Set
from dataclasses import dataclass

import numpy as np

from thegeodesy.metrology import Quantity, magnitude_in, u
from thegeodesy.referencing import Epoch

from ._position import Ellipsoid, Position, _label, _measurement
from ._spherical_cells import _area_fraction


@dataclass(frozen=True, slots=True)
class Site:
    """A named physical site and its position at a coordinate epoch.

    The same site may be observed repeatedly. The site ID is independent
    of the observation ID.
    """

    id: str
    position: Position

    def __post_init__(self):
        _label(self.id)
        if not isinstance(self.position, Position):
            raise TypeError("Supply a dated Position")


def _check_sites(sites):
    if len(sites) < 2 or not all(isinstance(s, Site) for s in sites):
        raise ValueError("Expected at least two sites")
    reference = sites[0].position
    for site in sites[1:]:
        p = site.position
        if p.frame != reference.frame or p.ellipsoid != reference.ellipsoid:
            raise ValueError("Sites must share a frame, body and ellipsoid")


@dataclass(frozen=True, slots=True)
class DirectedEndpoints:
    """Two sites in one frame, ordered for an end-minus-start difference.

    Coordinate epochs may differ. This pair specifies no intervening path.
    """

    start: Site
    end: Site

    def __post_init__(self):
        _check_sites((self.start, self.end))


@dataclass(frozen=True, slots=True)
class Line:
    """An ordered path through at least two sites in one frame.

    An explicit measurement model determines interpolation and averaging.
    No endpoint difference or quadrature rule is implied.
    """

    vertices: tuple[Site, ...]

    def __post_init__(self):
        if isinstance(self.vertices, Mapping | Set):
            raise TypeError("Supply vertices in traversal order")
        vertices = tuple(self.vertices)
        _check_sites(vertices)
        object.__setattr__(self, "vertices", vertices)


def paired_sites(ids, latitudes, longitudes, heights, *, ellipsoid, frame, epoch):
    """Locate ordered sites from paired geodetic coordinate vectors.

    Parameters
    ----------
    ids : iterable of str
        Ordered site IDs, with repetitions allowed.
    latitudes, longitudes, heights : Quantity or pint.Quantity
        Vectors with identical shape (n,). Supply geodetic latitude and
        east longitude with angle units and ellipsoidal height with length
        units. Each row describes one point. No broadcasting is applied.
    ellipsoid, frame, epoch
        As for `Position`. A single coordinate epoch applies to all sites.

    Returns
    -------
    tuple of Site
        One site per input row with its original signed source directions.

    Raises
    ------
    TypeError, ValueError
        For unordered or empty IDs, mismatched lengths or invalid coordinates.
    """
    if isinstance(ids, str | bytes | Set | Mapping):
        raise TypeError("Expected ordered site IDs")
    ids = tuple(ids)
    if not ids:
        raise ValueError("Expected at least one site")
    components = (latitudes, longitudes, heights)
    vectors = tuple(
        _measurement(q, unit, (len(ids),))
        for q, unit in zip(components, (u.rad, u.rad, u.m), strict=True)
    )
    return tuple(
        Site(
            key,
            Position.from_geodetic(
                *(q[i] for q in vectors), ellipsoid=ellipsoid, frame=frame, epoch=epoch
            ),
        )
        for i, key in enumerate(ids)
    )


def _edges(value, *, latitude):
    raw = magnitude_in(value, u.rad)
    if np.iscomplexobj(raw) or np.any(np.ma.getmask(raw)):
        raise ValueError("Expected real unmasked boundaries")
    edges = np.asarray(raw, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or not np.all(np.diff(edges) > 0)
    ):
        raise ValueError("Expected strictly increasing finite angular boundaries")
    if latitude and np.any(np.abs(edges) > np.pi / 2):
        raise ValueError("Invalid latitude boundary")
    # One rounding step when converting and subtracting unwrapped endpoints.
    if not latitude and edges[-1] - edges[0] > np.nextafter(2 * np.pi, np.inf):
        raise ValueError("Longitude span exceeds one turn")
    return tuple(map(float, edges))


@dataclass(frozen=True, slots=True, init=False, eq=False)
class GridCell:
    """Geodetic cell with explicit bounds at an ellipsoidal height.

    Parameters
    ----------
    latitudes, longitudes : pint.Quantity
        Two exact angle bounds per axis, south to north and west to east.
        Supply unwrapped longitudes, e.g. 170 to 190 degrees. The span
        cannot exceed one turn. Bounds are stored as tuples in radians.
    height : Quantity or pint.Quantity
        Scalar ellipsoidal height common to the cell, stored in metres.
    ellipsoid, frame, epoch
        As for `Position`. A cell specifies support only. The measurement
        model defines any weighting or integration within the bounds.
    """

    latitudes: tuple[float, float]
    longitudes: tuple[float, float]
    height: Quantity
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch

    def __init__(self, latitudes, longitudes, height, *, ellipsoid, frame, epoch):
        lat = _edges(latitudes, latitude=True)
        lon = _edges(longitudes, latitude=False)
        if len(lat) != 2 or len(lon) != 2:
            raise ValueError("Expected two bounds per axis")
        if (
            not isinstance(ellipsoid, Ellipsoid)
            or not isinstance(epoch, Epoch)
            or epoch.shape
        ):
            raise ValueError("Supply an ellipsoid and a single coordinate epoch")
        object.__setattr__(self, "latitudes", lat)
        object.__setattr__(self, "longitudes", lon)
        height = _measurement(height, u.m)
        if (
            height.nominal
            <= -ellipsoid.semi_major_axis * (1 - ellipsoid.flattening) ** 2
        ):
            raise ValueError("Height outside the regular geodetic domain")
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "ellipsoid", ellipsoid)
        object.__setattr__(self, "frame", _label(frame))
        object.__setattr__(self, "epoch", epoch)

    @property
    def spherical_area_fraction(self):
        """Fraction of the full sphere between these angular boundaries.

        Uses the same normalisation as SphericalCells.area_fractions.
        A common height changes the radius but cancels in the ratio.
        Raises ValueError for an ellipsoid with non-zero flattening.
        """
        if self.ellipsoid.flattening != 0:
            raise ValueError("A spherical area fraction requires a sphere")
        return float(_area_fraction(*self.latitudes, *self.longitudes))


def geodetic_cells(latitudes, longitudes, height, *, ellipsoid, frame, epoch):
    """Yield rectangular cell supports, with longitude varying fastest.

    Pass two independent, strictly increasing, unit-bearing vectors of
    latitude and unwrapped longitude edges. For m + 1 and n + 1 edges
    respectively, yield m times n `GridCell` objects in row order. Height
    and reference arguments are as for `GridCell`. Invalid edges or
    references raise TypeError or ValueError during iteration.
    """
    lat = _edges(latitudes, latitude=True)
    lon = _edges(longitudes, latitude=False)
    for i in range(len(lat) - 1):
        for j in range(len(lon) - 1):
            yield GridCell(
                u.Quantity(lat[i : i + 2], u.rad),
                u.Quantity(lon[j : j + 2], u.rad),
                height,
                ellipsoid=ellipsoid,
                frame=frame,
                epoch=epoch,
            )
