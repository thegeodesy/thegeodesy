"""Identity-preserving selection of observations and uncertainty responses."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace

import numpy as np

from thegeodesy.metrology import Quantity


def _ordered(items):
    if isinstance(items, str | bytes | Mapping | Set) or np.ma.isMaskedArray(items):
        raise TypeError("Expected an ordered sequence without implicit masking")
    return tuple(items)


def _ids(items):
    ids = _ordered(items)
    if not ids or any(
        not isinstance(key, str) or not key or key.strip() != key for key in ids
    ):
        raise ValueError("Supply nonempty observation IDs without outer whitespace")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate observation ID")
    return ids


@dataclass(frozen=True, slots=True, eq=False)
class ObservationVector:
    """Associate one measured scalar with each observation ID in order.

    Parameters
    ----------
    ids : iterable of str
        Unique, nonempty observation identifiers. Repeated measurements
        at one site need distinct IDs. Site identity is separate.
    values : Quantity
        A nonempty vector of shape (n,) in one physical unit. Signed
        sensitivities, unresolved contributions and their original source
        bases are retained.
    mask : iterable of bool, optional
        One flag per row. True excludes a row from `active` without
        discarding its value or uncertainty. By default all rows are active.

    Raises
    ------
    TypeError, ValueError
        For unordered, repeated or invalid IDs, a scalar, a mismatched
        length or a non-Boolean mask.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.metrology import Quantity
    >>> x = Quantity([12, 17] * u.mm, uncertainty=2)
    >>> rows = ObservationVector(["visit-1", "visit-2"], x, [True, False])
    >>> rows.active.ids
    ('visit-2',)
    >>> rows.take(["visit-2", "visit-1"]).values.nominal.m_as(u.mm).tolist()
    [17.0, 12.0]
    """

    ids: tuple[str, ...]
    values: Quantity
    mask: tuple[bool, ...] | None = None

    def __post_init__(self):
        ids = _ids(self.ids)
        if not isinstance(self.values, Quantity):
            raise TypeError("Supply a metrology Quantity")
        if self.values.nominal.shape != (len(ids),):
            raise ValueError("Expected one scalar per observation")
        flags = (False,) * len(ids) if self.mask is None else _ordered(self.mask)
        if len(flags) != len(ids) or not all(
            isinstance(v, bool | np.bool_) for v in flags
        ):
            raise ValueError("Expected one Boolean mask entry per observation")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "mask", tuple(map(bool, flags)))

    def positions(self, ids, *, require_all=False):
        """Return zero-based positions in requested observation order.

        Parameters
        ----------
        ids : iterable of str
            Nonempty ordered selection of distinct observation IDs.
        require_all : bool, optional
            Require a permutation of all rows, including masked rows.

        Returns
        -------
        numpy.ndarray
            Integer positions of shape (k,) for gathering associated data.

        Raises
        ------
        KeyError, TypeError, ValueError
            For missing, invalid or duplicate IDs, or an incomplete permutation.
        """
        if not isinstance(require_all, bool | np.bool_):
            raise TypeError("Expected a Boolean permutation flag")
        selected = _ids(ids)
        lookup = {key: i for i, key in enumerate(self.ids)}
        positions = np.fromiter((lookup[key] for key in selected), dtype=np.intp)
        if require_all and len(positions) != len(self.ids):
            raise ValueError("Expected a permutation of all observations")
        return positions

    def take(self, ids, *, require_all=False):
        """Select rows by ID, optionally requiring a complete permutation.

        Parameters are as for `positions`. The returned `ObservationVector`
        retains the unit and reorders the mask and signed response rows
        together. For selection matrix P and response matrix S, the result
        has responses P S and covariance P C Pᵀ. Source columns stay fixed.
        """
        order = self.positions(ids, require_all=require_all)
        return ObservationVector(
            tuple(self.ids[i] for i in order),
            self.values[order],
            tuple(self.mask[i] for i in order),
        )

    def with_mask(self, mask):
        """Return a new vector with one Boolean exclusion flag per row.

        Supply None to restore every row. Invalid flags or lengths raise
        ValueError. Unordered or implicitly masked inputs raise TypeError.
        Neither the values nor their sensitivities change.
        """
        return replace(self, mask=mask)

    @property
    def active(self):
        """Unmasked rows in input order. Raise ValueError if all are masked."""
        kept = [
            key
            for key, excluded in zip(self.ids, self.mask, strict=True)
            if not excluded
        ]
        if not kept:
            raise ValueError("All observations are masked")
        return self.take(kept)
