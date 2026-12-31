"""Spherical harmonics, numerical integration and planar kernels.

Geocentric latitudes are in radians and planar offsets are in metres.
"""

from ._cell_integrals import CellIntegral, integrate_cells
from ._coefficients import (
    Harmonics,
    harmonic_index,
    harmonic_size,
    packed_basis_response,
)
from ._integrals import legendre_moments, legendre_product_integrals
from ._legendre import LegendreTerms, associated_legendre, legendre
from ._longitude import (
    longitude_adjoint,
    longitude_count,
    longitude_synthesis,
    zonal_orders,
)
from ._planar import planar_kernel
from ._synthesis import AngularField, synthesis
from ._transforms import (
    Quadrature,
    analysis,
    analysis_adjoint,
    gauss_legendre_grid,
    grid_adjoint,
    grid_synthesis,
    synthesis_adjoint,
)

__all__ = [
    "AngularField",
    "CellIntegral",
    "Harmonics",
    "LegendreTerms",
    "Quadrature",
    "analysis",
    "analysis_adjoint",
    "associated_legendre",
    "gauss_legendre_grid",
    "grid_adjoint",
    "grid_synthesis",
    "harmonic_index",
    "harmonic_size",
    "integrate_cells",
    "legendre",
    "legendre_moments",
    "legendre_product_integrals",
    "longitude_adjoint",
    "longitude_count",
    "longitude_synthesis",
    "packed_basis_response",
    "planar_kernel",
    "synthesis",
    "synthesis_adjoint",
    "zonal_orders",
]
