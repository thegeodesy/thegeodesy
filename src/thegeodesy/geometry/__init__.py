"""Point coordinates and geometry within a reference frame."""

from ._confocal import Confocal, ConfocalMetric
from ._coordinates import (
    GeocentricCoordinates,
    GeodeticCoordinates,
    geocentric_to_geodetic,
    geodetic_to_geocentric,
)
from ._geodesic import (
    GeodesicDirect,
    GeodesicInverse,
    direct_geodesic,
    inverse_geodesic,
    spherical_distance,
)
from ._local import LocalFrame
from ._path import GeodesicPath, PathSamples
from ._position import CurvatureRadii, Ellipsoid, Geodetic, Position, Spherical
from ._spherical_cells import SphericalCells
from ._support import (
    DirectedEndpoints,
    GridCell,
    Line,
    Site,
    geodetic_cells,
    paired_sites,
)
from ._surface import (
    AuxiliaryLatitudes,
    auxiliary_latitudes,
    meridian_arc,
    parallel_arc,
)

__all__ = [
    "AuxiliaryLatitudes",
    "Confocal",
    "ConfocalMetric",
    "CurvatureRadii",
    "DirectedEndpoints",
    "Ellipsoid",
    "GeocentricCoordinates",
    "GeodesicDirect",
    "GeodesicInverse",
    "GeodesicPath",
    "Geodetic",
    "GeodeticCoordinates",
    "GridCell",
    "Line",
    "LocalFrame",
    "PathSamples",
    "Position",
    "Site",
    "Spherical",
    "SphericalCells",
    "auxiliary_latitudes",
    "direct_geodesic",
    "geocentric_to_geodetic",
    "geodetic_cells",
    "geodetic_to_geocentric",
    "inverse_geodesic",
    "meridian_arc",
    "paired_sites",
    "parallel_arc",
    "spherical_distance",
]
