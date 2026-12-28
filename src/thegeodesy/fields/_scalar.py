"""Associate a scalar observation with each evaluation site."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from thegeodesy import u
from thegeodesy.data import ObservationVector

from ._sites import FieldSites


def _check_rows(sites, rows):
    if not isinstance(sites, FieldSites) or not isinstance(rows, ObservationVector):
        raise TypeError("Expected FieldSites and an ObservationVector")
    if rows.ids != sites.ids:
        raise ValueError("Field rows must match the requested site order")


@dataclass(frozen=True, slots=True, eq=False)
class ScalarSamples:
    """Store one measured field value per dated point.

    Parameters
    ----------
    sites : FieldSites
        Ordered point supports, including repeated visits.
    rows : ObservationVector
        Values of shape (n,) in a common unit with exactly the requested
        evaluation IDs in order. True mask entries retain excluded values
        and their signed responses.

    Raises
    ------
    TypeError, ValueError
        If the supports or observations are invalid or misaligned.
    """

    sites: FieldSites
    rows: ObservationVector

    def __post_init__(self):
        _check_rows(self.sites, self.rows)

    def take(self, ids):
        """Select distinct evaluation IDs, retaining epochs and masks.

        Parameters
        ----------
        ids : iterable of str
            Nonempty ordered subset of the evaluation identifiers.

        Returns
        -------
        ScalarSamples
            Corresponding sites and observations in the requested order.

        Raises
        ------
        KeyError, TypeError, ValueError
            For missing, unordered, invalid or repeated identifiers.
        """
        rows = self.rows.take(ids)
        return ScalarSamples(
            FieldSites({k: self.sites.points[k] for k in rows.ids}), rows
        )


@dataclass(frozen=True, slots=True, eq=False)
class ScalarField:
    """Evaluate a scalar model in a specified output unit.

    Parameters
    ----------
    unit : pint.Unit
        Output unit in the shared registry.
    evaluate : callable
        Receives FieldSites and returns an ObservationVector in compatible
        units. The model supplies values, masks and uncertainty responses
        at the given epochs. No interpolation or motion is inferred.
    body : str, optional
        Restrict evaluation to this central body. Omit for a general model.

    Raises
    ------
    TypeError, ValueError
        For an invalid model, unit or body.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.fields import FieldSites, ScalarField
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> e = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position([6372, 0, 0]*u.km, e, "F", Epoch(2451545, scale="tt"))
    >>> points = FieldSites({"a": Site("A", p)})
    >>> def height(s):
    ...     return ObservationVector(s.ids, s.radii - 6371*u.km)
    >>> ScalarField(u.km, height, "Earth").sample(points).rows.values.nominal.magnitude.tolist()
    [1.0]
    """

    unit: u.Unit
    evaluate: Callable[[FieldSites], ObservationVector]
    body: str | None = None

    def __post_init__(self):
        if not isinstance(self.unit, u.Unit) or not callable(self.evaluate):
            raise TypeError("Supply a unit and callable scalar model")
        if self.body is not None and (
            not isinstance(self.body, str)
            or not self.body
            or self.body.strip() != self.body
        ):
            raise ValueError("Expected a nonempty body name")

    def sample(self, sites):
        """Evaluate at all supplied sites, preserving original order.

        Parameters
        ----------
        sites : FieldSites
            Dated locations in one body-fixed reference frame.

        Returns
        -------
        ScalarSamples
            One value per location, converted to the declared unit.

        Raises
        ------
        TypeError, ValueError
            For incompatible body, dimensions or observation order.
        """
        if not isinstance(sites, FieldSites):
            raise TypeError("Expected FieldSites")
        if self.body is not None and self.body != sites.body:
            raise ValueError("Sites and model must identify the same body")
        rows = self.evaluate(sites)
        _check_rows(sites, rows)
        return ScalarSamples(sites, replace(rows, values=rows.values.to(self.unit)))
