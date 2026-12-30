"""Detached first-order responses for restoring related measurements."""

from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

import numpy as np
from scipy import sparse

from ._quantity import Quantity, Source
from ._units import u


@dataclass(frozen=True, eq=False)
class SourceEffect:
    """Signed response to one scalar source or independent vector of errors.

    Attributes
    ----------
    key : UUID or tuple
        Source identity. A scoped key contains the UUID of a measurement
        collection, input name and optional correction flag.
    name : str
        Human-readable label. Several independent sources may have this label.
    known : bool
        True for a response to a unit standard deviation. False retains a
        derivative for an unresolved source, including its sign.
    width : int
        Number of independent directions in the original source basis.
    data, indices, indptr : ndarray
        Compressed sparse row values, column indices and row offsets.
        Each output element has one row, in the nominal unit. The columns
        keep their original meaning across subsets and permutations.
    """

    key: UUID | tuple
    name: str
    known: bool
    width: int
    data: np.ndarray
    indices: np.ndarray
    indptr: np.ndarray

    @classmethod
    def _capture(cls, source, matrix):
        response = matrix.tocsr(copy=True)
        # Products often emit unsorted indices. Their order determines
        # the floating-point summation order of a restored budget.
        if (
            not response.has_canonical_format
            and not response.sorted_indices().has_canonical_format
        ):
            response.sum_duplicates()
        return cls(
            source.key,
            source.name,
            source.known,
            response.shape[1],
            response.data,
            response.indices,
            response.indptr,
        )

    def _matrix(self, rows):
        """Check the structure before passing external arrays to SciPy."""
        if type(self.width) is not int or self.width < 1:
            raise ValueError("Invalid source definition")
        values, columns, offsets = self.data, self.indices, self.indptr
        if (
            any(
                not isinstance(a, np.ndarray) or a.ndim != 1 or np.ma.is_masked(a)
                for a in (values, columns, offsets)
            )
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or columns.dtype.kind != "i"
            or offsets.dtype.kind != "i"
            or len(offsets) != rows + 1
            or len(values) != len(columns)
            or offsets[0] != 0
            or offsets[-1] != len(values)
            or np.any(offsets[1:] < offsets[:-1])
            or np.any(columns < 0)
            or np.any(columns >= self.width)
        ):
            raise ValueError(f"Invalid sparse response for {self.name}")
        matrix = sparse.csr_matrix(
            (values, columns, offsets), shape=(rows, self.width), copy=True
        )
        if (
            not matrix.has_canonical_format
            and not matrix.sorted_indices().has_canonical_format
        ):
            raise ValueError(f"Duplicate columns for {self.name}")
        return matrix


class SourceRegistry:
    """Check the consistency of source definitions across related restores.

    Use a single registry for a group of independently captured quantities.
    A source retains its identity even without a registry. The registry
    detects conflicting labels, uncertainty status and basis dimensions
    before accepting a second definition. Signed responses may differ
    between observations. Failed restores leave the registry unchanged.
    """

    def __init__(self):
        self._definitions = {}

    def _register(self, effect):
        definition = (effect.name, effect.known, effect.width)
        if self._definitions.setdefault(effect.key, definition) != definition:
            raise ValueError(f"Conflicting definition for source {effect.name}")

    @contextmanager
    def transaction(self):
        """Stage a group of restores and commit only on normal exit.

        Yields
        ------
        SourceRegistry
            Isolated registry with the current definitions. Pass it to
            each restore. Exceptions propagate and discard the entire group.
        """
        staged = SourceRegistry()
        staged._definitions = self._definitions.copy()
        yield staged
        self._definitions = staged._definitions.copy()


@dataclass(frozen=True, eq=False)
class QuantityState:
    """Nominal quantity and the original signed response to every source.

    Attributes
    ----------
    nominal : pint.Quantity
        Scalar or nonempty vector, including its physical unit.
    effects : tuple of SourceEffect
        One sparse response per source in budget order. An exact value
        has no effects. An unknown contribution can cancel in a difference.
    origin : QuantityState, optional
        The record in the original response basis. Retaining it avoids
        rounding an inverse scale product into a spurious unresolved
        contribution. An estimate computed in the displayed unit may
        round on conversion to the original unit. Nested origins are invalid.

    Examples
    --------
    Restore two measurements independently. Their shared calibration
    contributes 0.36 mm² to the covariance and cancels from the difference.

    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.metrology import QuantityState, SourceRegistry
    >>> zero = Quantity(0*u.mm, uncertainty=0.6, name="common zero")
    >>> a = QuantityState.capture(Quantity(10*u.mm, uncertainty=0.8) + zero)
    >>> b = QuantityState.capture(Quantity(11*u.mm, uncertainty=0.8) + zero)
    >>> sources = SourceRegistry()
    >>> second, first = b.restore(sources), a.restore(sources)
    >>> float(first.covariance(second).magnitude)
    0.36
    >>> round(float((second - first).uncertainty.std.magnitude), 6)
    1.131371
    """

    nominal: u.Quantity
    effects: tuple[SourceEffect, ...]
    origin: "QuantityState | None" = None

    @classmethod
    def capture(cls, quantity: Quantity) -> "QuantityState":
        """Copy the nominal value and sparse effects without forming covariance.

        Parameters
        ----------
        quantity : Quantity
            Scalar or vector with known, unknown or exact inputs.

        Returns
        -------
        QuantityState
            Detached arrays and source identities. Keeping the original
            basis preserves correlations across separate captures.

        Raises
        ------
        TypeError
            If the input does not carry an uncertainty model.
        """
        if not isinstance(quantity, Quantity):
            raise TypeError("Expected a Quantity")
        return cls(
            quantity.nominal,
            tuple(SourceEffect._capture(s, a) for s, a in quantity._effects.items()),
            None if quantity._origin is None else cls.capture(quantity._origin),
        )

    def restore(self, sources: SourceRegistry | None = None) -> Quantity:
        """Restore the quantity and its dependence on other measurements.

        Parameters
        ----------
        sources : SourceRegistry, optional
            Validate and record source definitions in this registry on
            success. The default validates this record independently.

        Returns
        -------
        Quantity
            Independent arrays with the original units and source keys.
            No new uncertainty components are introduced.

        Raises
        ------
        TypeError, ValueError
            For malformed nominal data, duplicate sources, invalid sparse
            responses or inconsistent definitions.
        """
        if sources is None:
            sources = SourceRegistry()
        if not isinstance(sources, SourceRegistry):
            raise TypeError("Expected a SourceRegistry")
        value = self.nominal
        if (
            not isinstance(value, u.Quantity)
            or value.ndim > 1
            or not value.size
            or value.magnitude.dtype.kind not in "fiu"
            or not np.isfinite(value.magnitude).all()
            or np.any(getattr(value.magnitude, "mask", False))
        ):
            raise ValueError("Expected a finite scalar or vector with units")
        responses = {}
        keys = set()
        with sources.transaction() as staged:
            for effect in self.effects:
                if not isinstance(effect, SourceEffect):
                    raise TypeError("Expected a SourceEffect")
                source = Source(effect.name, effect.known, effect.key)
                matrix = effect._matrix(value.size)
                if effect.key in keys:
                    raise ValueError("Duplicate uncertainty source")
                keys.add(effect.key)
                staged._register(effect)
                responses[source] = matrix
            current = Quantity.from_responses(value, responses)
            if self.origin is None:
                return current
            if (
                not isinstance(self.origin, QuantityState)
                or self.origin.origin is not None
            ):
                raise ValueError("Invalid conversion origin")
            original = self.origin.restore(staged)
            converted = original.to(value.units)
            if tuple(converted._effects) != tuple(responses) or any(
                (converted._effects[key] != matrix).nnz
                for key, matrix in responses.items()
            ):
                raise ValueError("Inconsistent conversion origin")
            if np.array_equal(converted.nominal.magnitude, value.magnitude):
                return converted
            # When the estimate was evaluated in the displayed unit,
            # the original nominal must match its exact conversion in
            # the other direction. Signed responses still match above.
            if not np.array_equal(
                value.m_as(original.original_unit), original.nominal.magnitude
            ):
                raise ValueError("Inconsistent conversion origin")
            try:
                return converted._with_displayed_nominal(value)
            except FloatingPointError as exc:
                raise ValueError("Inconsistent conversion origin") from exc
