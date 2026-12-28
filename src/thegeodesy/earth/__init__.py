"""Physical responses of the Earth."""

from ._permanent import TideCorrections, permanent_tide, tide_c20, tide_corrections

__all__ = ["TideCorrections", "permanent_tide", "tide_c20", "tide_corrections"]
