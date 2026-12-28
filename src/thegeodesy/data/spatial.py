"""Keep physical support aligned with measured rows by identity."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from thegeodesy.geometry import DirectedEndpoints, GridCell, Line, Site

from ._observations import ObservationVector

__all__ = ["LocatedObservations", "Support"]

type Support = Site | DirectedEndpoints | Line | GridCell


@dataclass(frozen=True, slots=True, eq=False)
class LocatedObservations:
    """Associate physical support with every observation, including exclusions.

    Parameters
    ----------
    observations : ObservationVector
        Ordered values, uncertainty and mask.
    support : mapping of str to Site, DirectedEndpoints, Line or GridCell
        One physical support per observation ID. The mapping is copied
        in observation order. Site IDs may repeat. The caller determines
        the physical meaning of a measurement at each support.

    Raises
    ------
    ValueError, TypeError
        If the keys differ from the observation IDs or any support is invalid.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.data.spatial import LocatedObservations
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.referencing import Epoch
    >>> globe = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6371, 0, 0]*u.km, globe, "survey", Epoch(2451545, scale="tt"))
    >>> v = ObservationVector(["1", "2"], Quantity([7, 8]*u.mm, uncertainty=1))
    >>> rows = LocatedObservations(v, {key: Site("pier", p) for key in v.ids})
    >>> list(rows.take(["2", "1"]).support)
    ['2', '1']
    """

    observations: ObservationVector
    support: Mapping[str, Support]

    def __post_init__(self):
        if not isinstance(self.observations, ObservationVector) or not isinstance(
            self.support, Mapping
        ):
            raise TypeError("Expected observations and a support mapping")
        ids = self.observations.ids
        if set(ids) != set(self.support):
            raise ValueError("Support must match all observation IDs")
        ordered = {key: self.support[key] for key in ids}
        if not all(
            isinstance(s, Site | DirectedEndpoints | Line | GridCell)
            for s in ordered.values()
        ):
            raise TypeError("Unsupported observation geometry")
        object.__setattr__(self, "support", MappingProxyType(ordered))

    def take(self, ids, *, require_all=False):
        """Return the selected observations and supports in requested ID order.

        See `ObservationVector.take` for selection and permutation checks.
        """
        rows = self.observations.take(ids, require_all=require_all)
        return LocatedObservations(rows, {key: self.support[key] for key in rows.ids})

    @property
    def active(self):
        """Return only active observations, preserving their physical support."""
        rows = self.observations.active
        return LocatedObservations(rows, {key: self.support[key] for key in rows.ids})
