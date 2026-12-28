"""Field evaluation on ordered, dated point supports."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from thegeodesy import u
from thegeodesy.geometry import Site
from thegeodesy.metrology import Quantity, propagate


@dataclass(frozen=True, slots=True, eq=False)
class FieldSites:
    """Identify ordered field evaluations by their point supports.

    Parameters
    ----------
    points : mapping of str to thegeodesy.geometry.Site
        Unique evaluation IDs in desired output order. Site names may
        repeat. Each position supplies its body, reference ellipsoid,
        frame and coordinate epoch. All positions must share the same
        frame and surface. The caller propagates motion to the requested
        epochs before evaluating the field.

    Raises
    ------
    TypeError, ValueError
        If a point, identifier or spatial reference is missing or incompatible.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> earth = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([0, 0, 6371]*u.km, earth, "F", Epoch(2451545, scale="tt"))
    >>> sites = FieldSites({"visit": Site("pier", p)})
    >>> sites.radii.nominal.m_as(u.km).tolist()
    [6371.0]
    """

    points: Mapping[str, Site]

    def __post_init__(self):
        if not isinstance(self.points, Mapping) or not self.points:
            raise ValueError("Supply a nonempty mapping of evaluation IDs to sites")
        points = dict(self.points)
        for key, site in points.items():
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("Expected a nonempty evaluation ID")
            if not isinstance(site, Site):
                raise TypeError("Supply a dated Site for every evaluation")
        first = next(iter(points.values())).position
        for site in points.values():
            p = site.position
            if p.frame != first.frame or p.ellipsoid != first.ellipsoid:
                raise ValueError("Incompatible body, ellipsoid or reference frame")
        object.__setattr__(self, "points", MappingProxyType(points))

    @property
    def ids(self):
        """Evaluation identifiers in output order."""
        return tuple(self.points)

    @property
    def body(self):
        """Central body named by the reference ellipsoid."""
        return next(iter(self.points.values())).position.ellipsoid.body

    @property
    def frame(self):
        """Body-fixed frame realisation."""
        return next(iter(self.points.values())).position.frame

    @property
    def epochs(self):
        """Scalar coordinate epochs, in site order with their original scales."""
        return tuple(site.position.epoch for site in self.points.values())

    @property
    def xyz(self):
        """Cartesian coordinates in metres as x₁, y₁, z₁, … with shared sources."""
        return Quantity.stack(
            site.position.xyz[i] for site in self.points.values() for i in range(3)
        )

    @property
    def radii(self):
        """Geocentric radii in metres, retaining shared coordinate uncertainty."""
        radii = []
        for site in self.points.values():
            xyz = site.position.xyz
            v = xyz.nominal.m_as(u.m)
            r = np.hypot.reduce(v)
            # dr/dx_i = x_i/r even on the rotation axis. Exact zeros
            # exclude unknown transverse errors from this linearisation.
            radii.append(propagate(r * u.m, (xyz, v[None, :] / r)))
        return Quantity.stack(radii)
