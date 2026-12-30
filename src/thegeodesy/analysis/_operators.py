"""Linear observations with ordered samples and signed source propagation."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import chain
from math import fsum, isclose, isfinite
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix


def _weights(values):
    from thegeodesy.data._observations import _ordered

    weights = _ordered(values)
    if not weights or any(
        isinstance(w, bool) or not isinstance(w, Real) or not isfinite(w)
        for w in weights
    ):
        raise ValueError("Supply finite numerical weights")
    return tuple(map(float, weights))


def _mean(weights, values, *, complete=True):
    # Centre nearby readings for exact unit gain. For values spanning
    # zero or more than a factor of two, subtracting the anchor could
    # erase small terms. Sum the original products in that case.
    base = float(values[0])
    if complete and base and all(0.5 <= float(x) / base <= 2 for x in values):
        changes = (w * (x - base) for w, x in zip(weights, values, strict=True))
        return fsum(chain((base,), changes))
    return fsum(w * x for w, x in zip(weights, values, strict=True))


def _mean_response(weights, matrix):
    # Group only occupied source columns, including unresolved directions.
    # An omitted entry is an exact zero and precludes centring that column.
    m = matrix.tocoo()
    columns, first, counts = np.unique(m.col, return_index=True, return_counts=True)
    values = m.data[first] * weights[m.row[first]]
    repeated = np.flatnonzero(counts > 1)
    if repeated.size:
        order = np.argsort(m.col, kind="stable")
        ends = np.cumsum(counts)
        for k in repeated:
            idx = order[ends[k] - counts[k] : ends[k]]
            values[k] = _mean(
                weights[m.row[idx]], m.data[idx], complete=len(idx) == len(weights)
            )
    return csr_matrix((values, columns, [0, len(columns)]), shape=(1, m.shape[1]))


def _integer_outputs(nominal, ids, rows):
    """Choose one lossless dtype for absolute levels and directed changes."""
    readings = dict(zip(ids, map(int, nominal.magnitude), strict=True))
    results = {}
    for name, row in rows.items():
        if row.kind == "absolute":
            results[name] = readings[row.samples[0]]
        elif row.kind == "difference":
            # Subtract Python integers. Fixed-width arithmetic can wrap and
            # casting the endpoints first loses adjacent values above 2**53.
            start, end = row.samples
            results[name] = readings[end] - readings[start]

    if len(results) == len(rows):
        low, high = min(results.values()), max(results.values())
        for dtype in (nominal.dtype, np.dtype("int64"), np.dtype("uint64")):
            bounds = np.iinfo(dtype)
            if bounds.min <= low and high <= bounds.max:
                return {name: dtype.type(value) for name, value in results.items()}

    # Means require floating point. Large unsigned levels and a negative
    # change can also lack a common integer type. Never silently round a
    # level or change when stacking heterogeneous rows.
    if any(int(float(value)) != value for value in results.values()):
        raise ValueError("No common exact representation for the observation rows")
    return {name: float(value) for name, value in results.items()}


@dataclass(frozen=True, slots=True)
class ObservationRow:
    """Define an absolute sample, directed difference or weighted mean.

    Parameters
    ----------
    kind : {'absolute', 'difference', 'mean'}
        A sample, end minus start, or an affine combination.
    samples : sequence of str
        Distinct input identifiers in coefficient order.
    weights : sequence of float
        Fixed dimensionless coefficients. Specify (1,) for an absolute
        sample or (-1, 1) for a difference. Signed mean coefficients must
        sum to unity with `math.fsum`. Use `mean` for rounded inputs.

    Raises
    ------
    TypeError, ValueError
        For invalid IDs, direction or coefficients.
    """

    kind: str
    samples: tuple[str, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        from thegeodesy.data._observations import _ids

        samples = _ids(self.samples)
        weights = _weights(self.weights)
        if len(samples) != len(weights):
            raise ValueError("Supply one weight per sample")
        if not isinstance(self.kind, str):
            raise TypeError("Expected a row kind")
        if self.kind == "mean":
            if fsum(weights) != 1:
                raise ValueError("Mean weights must sum to one at binary64 precision")
        elif weights != {"absolute": (1.0,), "difference": (-1.0, 1.0)}.get(self.kind):
            raise ValueError("Invalid observation kind, weights or direction")
        object.__setattr__(self, "samples", samples)
        object.__setattr__(self, "weights", weights)

    @classmethod
    def mean(cls, terms):
        """Normalise a weighted mean rounded within 1e-14 of unit gain.

        Parameters
        ----------
        terms : mapping of str to float
            Finite signed coefficients keyed by input ID in evaluation order.

        Returns
        -------
        ObservationRow
            Weights divided by their accurately summed total.

        Raises
        ------
        TypeError, ValueError
            For invalid inputs, excessive rounding or non-unit final sum.
        """
        if not isinstance(terms, Mapping):
            raise TypeError("Supply a mapping of samples to weights")
        w = _weights(terms.values())
        total = fsum(w)
        if not isclose(total, 1.0, rel_tol=0, abs_tol=1e-14):
            raise ValueError("Mean weights must sum to one")
        return cls("mean", tuple(terms), tuple(a / total for a in w))

    def _apply(self, q, integer_value=None):
        from thegeodesy import u
        from thegeodesy.metrology import Quantity, propagate
        from thegeodesy.metrology._quantity import _increment

        if self.kind == "absolute":
            if integer_value is not None:
                return q[0].with_nominal(u.Quantity(integer_value, q.nominal.units))
            return q[0]
        if self.kind == "difference":
            v = q.nominal
            if integer_value is not None:
                change = integer_value
            else:
                start, end = v.magnitude.astype(
                    np.result_type(v.dtype, float), copy=False
                )
                change = end - start
            nominal = u.Quantity(change, _increment(v.units))
            return propagate(nominal, (q, [self.weights]))

        # Ignore exact zero coefficients when choosing a centre. Centre
        # both nominal values and source responses to preserve common offsets.
        w = np.asarray(self.weights)
        active = np.flatnonzero(w)
        if len(active) != len(w):
            q = q[active]
            w = w[active]
        v = q.nominal
        return Quantity.from_responses(
            u.Quantity(_mean(w, v.magnitude), v.units),
            {
                source: _mean_response(w, matrix)
                for source, matrix in q.responses.items()
            },
        )


@dataclass(frozen=True, slots=True, eq=False)
class ObservationOperator:
    """Map identified scalar samples to an ordered set of observations.

    Parameters
    ----------
    ids : sequence of str
        Complete input order. Each ID must occur in at least one row.
    rows : mapping of str to ObservationRow
        Observation IDs in output order with their fixed coefficients.

    Raises
    ------
    TypeError, ValueError
        For invalid identifiers, missing samples or unused inputs.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.metrology import Quantity
    >>> q = Quantity([2,5]*u.mm, uncertainty=1)
    >>> row = ObservationRow("difference", ("a","b"), (-1,1))
    >>> op = ObservationOperator(("b","a"), {"change": row})
    >>> op.apply(ObservationVector(op.ids,q)).values.nominal.m_as(u.mm).tolist()
    [-3.0]
    """

    ids: tuple[str, ...]
    rows: Mapping[str, ObservationRow]

    def __post_init__(self):
        from thegeodesy.data._observations import _ids

        ids = _ids(self.ids)
        if not isinstance(self.rows, Mapping):
            raise TypeError("Supply a mapping of observation IDs to rows")
        rows = dict(self.rows)
        _ids(tuple(rows))
        if not all(isinstance(r, ObservationRow) for r in rows.values()):
            raise TypeError("Expected observation rows")
        if {k for row in rows.values() for k in row.samples} != set(ids):
            raise ValueError("Supply exactly the samples used by the operator")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "rows", MappingProxyType(rows))

    @property
    def matrix(self):
        """Detached dimensionless CSR matrix in output and input order."""
        index = {k: i for i, k in enumerate(self.ids)}
        weights, columns, pointers = [], [], [0]
        for row in self.rows.values():
            weights.extend(row.weights)
            columns.extend(index[k] for k in row.samples)
            pointers.append(len(weights))
        return csr_matrix(
            (weights, columns, pointers), shape=(len(self.rows), len(index))
        )

    def apply(self, samples):
        """Reduce values and signed responses in the original units.

        Parameters
        ----------
        samples : ObservationVector
            Unmasked observations in exact input order. Supply linear
            units when mixing differences and absolute values.

        Returns
        -------
        ObservationVector
            Values in output order. Integer endpoints are subtracted
            exactly. Absolute levels and differences retain their integer
            dtype when possible. Otherwise they use a common 64-bit integer
            type or exact binary64 values. Combining them with means
            requires binary64 representation. Floating differences use
            at least binary64 precision. Centring preserves unit gain on
            a shared offset in a mean. For known covariance C the result
            has covariance A C Aᵀ, with operator matrix A.
            Unresolved sources retain their signed sensitivities.

        Raises
        ------
        TypeError, ValueError
            For invalid, masked or reordered samples or incompatible units.
            The integer levels and differences must admit a common exact
            output dtype. Evaluate incompatible rows separately.
        """
        # Metrology itself uses the lower-level analysis routines.
        from thegeodesy.data import ObservationVector
        from thegeodesy.metrology import Quantity

        if (
            not isinstance(samples, ObservationVector)
            or samples.ids != self.ids
            or any(samples.mask)
        ):
            raise ValueError("Expected unmasked samples in operator order")
        kinds = {row.kind for row in self.rows.values()}
        v = samples.values.nominal
        if "difference" in kinds and len(kinds) > 1 and (v - v).units != v.units:
            raise ValueError("Use linear units for mixed observations")

        integers = {}
        if v.dtype.kind in "iu" and ("difference" in kinds or len(kinds) > 1):
            integers = _integer_outputs(v, self.ids, self.rows)
        index = {k: i for i, k in enumerate(self.ids)}
        values = Quantity.stack(
            row._apply(
                samples.values[[index[k] for k in row.samples]], integers.get(name)
            )
            for name, row in self.rows.items()
        )
        return ObservationVector(tuple(self.rows), values)
