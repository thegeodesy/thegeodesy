"""Basic algorithms for geodesy and related fields."""

from importlib.metadata import version

from .metrology import u

__all__ = ["__version__", "u"]
__version__ = version("thegeodesy")
