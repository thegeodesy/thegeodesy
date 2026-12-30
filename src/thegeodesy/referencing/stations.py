"""Supplied station motion and local ties within one terrestrial frame."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from itertools import pairwise

from thegeodesy.geometry import Ellipsoid, Site
from thegeodesy.geometry._position import _label, _measurement
from thegeodesy.metrology import Quantity, u

from ._epochs import Epoch

__all__ = ["HeightAboveMark", "LocalTie", "StationHistory", "StationSegment"]

_JULIAN_YEAR_NS = 31_557_600 * 10**9


def _epoch(value):
    if not isinstance(value, Epoch) or value.shape:
        raise ValueError("Expected a scalar station epoch")
    return value


def _elapsed(left, right):
    """Compare solutions at the nanosecond resolution used for motion."""
    _epoch(left)._difference(_epoch(right))
    return int((left - right).nanoseconds)


@dataclass(frozen=True, slots=True, eq=False)
class StationSegment:
    """Apply a supplied constant Cartesian velocity over one validity interval.

    Parameters
    ----------
    site : Site
        Mark coordinates in a named frame at the solution reference epoch.
    velocity : Quantity or pint.Quantity
        Three Cartesian components in units of length per time. Stored in
        metres per Julian year of 365.25 days, each of 86400 SI seconds.
        Supply a zero vector for a stationary mark.
    start, end : Epoch
        Inclusive start and exclusive end of validity. All epochs must
        use the same scale and, for UTC, the same leap-second table.
    reference : str
        Identifier of the source solution or motion assumption.

    Notes
    -----
    Apply X(t) = X(t0) + V (t - t0), retaining signed responses from
    both terms. Times are treated as exact to the nearest nanosecond
    for validity and propagation. Elapsed time across UTC leap
    seconds is computed in TAI. A step needs a separate segment.
    No frame transformation or additional displacement is inferred.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch, Interval
    >>> from thegeodesy.referencing.stations import StationSegment
    >>> t = Epoch(2451545, scale="tt")
    >>> year = 31557600 * 10**9
    >>> surface = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6371000, 0, 0]*u.m, surface, "test", t)
    >>> seg = StationSegment(Site("A", p), [0, 10, 0]*u.mm/u.year,
    ...                      t, t + Interval(2*year), "constant rate")
    >>> float(seg.at(t + Interval(year)).position.xyz.nominal.m_as(u.mm)[1])
    10.0
    """

    site: Site
    velocity: Quantity
    start: Epoch
    end: Epoch
    reference: str

    def __post_init__(self):
        if not isinstance(self.site, Site):
            raise TypeError("Expected a Site")
        if _elapsed(self.end, self.start) <= 0:
            raise ValueError("Expected increasing validity bounds")
        _elapsed(self.start, self.site.position.epoch)
        _label(self.reference)
        object.__setattr__(
            self, "velocity", _measurement(self.velocity, u.m / u.year, (3,))
        )

    def at(self, epoch):
        """Return the site propagated to a scalar epoch within this segment.

        Raise ValueError for a time outside [start, end) or an incompatible
        scale. Elapsed time must fit the signed nanosecond interval range.
        """
        if _elapsed(epoch, self.start) < 0 or _elapsed(epoch, self.end) >= 0:
            raise ValueError("Epoch outside station segment")
        p = self.site.position
        years = _elapsed(epoch, p.epoch) / _JULIAN_YEAR_NS
        xyz = p.xyz + self.velocity * (years * u.year)
        return Site(self.site.id, replace(p, xyz=xyz, epoch=epoch))


@dataclass(frozen=True, slots=True, eq=False)
class StationHistory:
    """Ordered, disjoint solution segments for one mark and one frame.

    Supply a nonempty sequence of `StationSegment` objects in increasing
    time order. Gaps are allowed. No interpolation across gaps or steps
    is performed.
    """

    segments: tuple[StationSegment, ...]

    def __post_init__(self):
        if isinstance(self.segments, Set | Mapping):
            raise TypeError("Expected an ordered history")
        segments = tuple(self.segments)
        if not segments or not all(isinstance(s, StationSegment) for s in segments):
            raise ValueError("Supply one or more station segments")
        first = segments[0].site
        for previous, current in pairwise(segments):
            if _elapsed(current.start, previous.end) < 0:
                raise ValueError("Overlapping or unordered station segments")
            p = current.site.position
            if (
                current.site.id != first.id
                or p.frame != first.position.frame
                or p.ellipsoid != first.position.ellipsoid
            ):
                raise ValueError("Segments must share a mark, frame and ellipsoid")
        object.__setattr__(self, "segments", segments)

    def at(self, epoch):
        """Return the Site at a scalar epoch or raise ValueError in a gap."""
        for segment in self.segments:
            if _elapsed(epoch, segment.start) >= 0 and _elapsed(epoch, segment.end) < 0:
                return segment.at(epoch)
        raise ValueError("No station solution at this epoch")

    def apply_ties(self, ties, *, common_motion):
        r"""Transfer the history to a mark sharing the source velocity.

        Parameters
        ----------
        ties : ordered iterable of LocalTie
            One measured target minus source XYZ displacement per segment,
            in segment order. All ties must lead to the same mark. Each
            measurement epoch must lie in its segment's [start, end)
            interval, on the same scale and UTC table where applicable.
        common_motion : bool
            Pass True explicitly to assume a constant Cartesian displacement
            within each segment. A tie alone cannot establish this assumption.

        Returns
        -------
        StationHistory
            New target history with the original coordinate epochs, velocities,
            solution references, validity intervals and gaps. Coordinates
            in metres retain shared errors with the source and ties.
            Keep the measured ties separately for survey provenance.

        Raises
        ------
        TypeError, ValueError
            For missing common motion, invalid tie order, count, endpoints,
            frame, ellipsoid, epoch or coordinates.
        OverflowError
            If an elapsed interval exceeds the signed nanosecond range.

        Notes
        -----
        Use the linear motion term and the common-velocity constraint
        for co-located marks in [1]_. Equal velocities imply that the
        displacement :math:`\Delta X` measured at the tie epoch also applies
        at the coordinate epoch :math:`t_0`. Thus at a valid time :math:`t`,

        .. math::

            X_B(t) = X_A(t_0) + \Delta X + V_A (t-t_0).

        The velocity in metres per Julian year acts once, even when
        :math:`t_0` lies outside the validity interval. No frame change,
        relative motion or other displacement is modelled.

        References
        ----------
        .. [1] IERS (2019). Terrestrial reference systems and frames.
           IERS Conventions (2010), chapter 4, update of 1 April 2019,
           section 4.1.5, equation (4.13) and discussion on pp. 5-6.
           https://iers-conventions.obspm.fr/content/chapter4/icc4.pdf

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.geometry import Ellipsoid, Position, Site
        >>> from thegeodesy.referencing import Epoch, Interval
        >>> from thegeodesy.referencing.stations import (
        ...     LocalTie, StationHistory, StationSegment)
        >>> t = Epoch(2451545, scale="tt")
        >>> year = Interval(31557600 * 10**9)
        >>> globe = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
        >>> a = Site("A", Position([6371000, 0, 0]*u.m, globe, "F", t))
        >>> v = [0, 0.1, 0]*u.m/u.year
        >>> segment = StationSegment(a, v, t, t + year + year, "rate")
        >>> tie = LocalTie("A", "B", [0, 2, 0]*u.m, globe, "F", t, "survey")
        >>> target = StationHistory([segment]).apply_ties([tie], common_motion=True)
        >>> float(target.at(t + year).position.xyz.nominal.m_as(u.m)[1])
        2.1
        """
        if common_motion is not True:
            raise ValueError("Confirm common motion with common_motion=True")
        if isinstance(ties, Set | Mapping):
            raise TypeError("Expected ties in station segment order")
        ties = tuple(ties)
        if len(ties) != len(self.segments) or not all(
            isinstance(tie, LocalTie) for tie in ties
        ):
            raise ValueError("Supply one LocalTie per station segment")

        segments = []
        for segment, tie in zip(self.segments, ties, strict=True):
            # Validate at the survey epoch. Store the shift at the original
            # coordinate epoch so at() accounts for the entire motion.
            measured = tie.apply(segment.at(tie.epoch))
            origin = segment.site.position
            site = Site(measured.id, replace(origin, xyz=origin.xyz + tie.delta))
            segments.append(replace(segment, site=site))
        return StationHistory(segments)


@dataclass(frozen=True, slots=True, eq=False)
class LocalTie:
    """A directed Cartesian displacement between named marks.

    Parameters
    ----------
    start, end : str
        Distinct source and target mark IDs.
    delta : Quantity or pint.Quantity
        Target minus source XYZ in length units, stored in metres.
    ellipsoid, frame, epoch
        Surface, frame and scalar tie epoch. These must match the source
        coordinates. Propagate motion to the tie epoch first.
    reference : str
        Survey or solution identifying the displacement.
    """

    start: str
    end: str
    delta: Quantity
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch
    reference: str

    def __post_init__(self):
        if _label(self.start) == _label(self.end):
            raise ValueError("A tie needs distinct mark IDs")
        _epoch(self.epoch)
        _label(self.frame)
        _label(self.reference)
        if not isinstance(self.ellipsoid, Ellipsoid):
            raise TypeError("Expected an Ellipsoid")
        object.__setattr__(self, "delta", _measurement(self.delta, u.m, (3,)))

    def apply(self, site):
        """Return the target Site, preserving shared position and tie errors.

        A wrong start mark, reference surface, frame or epoch raises ValueError.
        """
        if not isinstance(site, Site) or site.id != self.start:
            raise ValueError("Wrong start mark for local tie")
        p = site.position
        if (
            p.frame != self.frame
            or p.ellipsoid != self.ellipsoid
            or _elapsed(p.epoch, self.epoch) != 0
        ):
            raise ValueError("Tie frame, ellipsoid or epoch mismatch")
        return Site(self.end, replace(p, xyz=p.xyz + self.delta))

    def reversed(self):
        """Return the opposite tie with negated displacement and responses."""
        return replace(self, start=self.end, end=self.start, delta=-1 * self.delta)


@dataclass(frozen=True, slots=True, eq=False)
class HeightAboveMark:
    """Signed offset along the ellipsoid normal through a named mark.

    Parameters
    ----------
    mark : str
        Physical origin of the local measurement.
    height : Quantity or pint.Quantity
        Scalar length, positive upwards, stored in metres. Use only when
        the stated vertical is the ellipsoid normal. A plumb-line offset
        requires an independently supplied direction or Cartesian tie.
    """

    mark: str
    height: Quantity

    def __post_init__(self):
        _label(self.mark)
        object.__setattr__(self, "height", _measurement(self.height, u.m))

    def locate(self, origin, *, point):
        """Return a Site at the offset above the supplied origin Site.

        Supply a distinct target identifier as `point`. A missing or wrong
        origin, singular normal coordinates or an invalid target raises
        ValueError. Frame and epoch are inherited from the origin.
        """
        if not isinstance(origin, Site) or origin.id != self.mark:
            raise ValueError("Wrong origin mark for height")
        if _label(point) == self.mark:
            raise ValueError("Expected a distinct target point")
        return Site(point, origin.position.offset_normal(self.height))
