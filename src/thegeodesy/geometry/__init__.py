"""Point coordinates and geometry within a reference frame."""

from ._confocal import Confocal, ConfocalMetric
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
    "GeodesicDirect",
    "GeodesicInverse",
    "GeodesicPath",
    "Geodetic",
    "GridCell",
    "Line",
    "LocalFrame",
    "PathSamples",
    "Position",
    "Site",
    "Spherical",
    "auxiliary_latitudes",
    "direct_geodesic",
    "geodetic_cells",
    "inverse_geodesic",
    "meridian_arc",
    "paired_sites",
    "parallel_arc",
    "spherical_distance",
]
