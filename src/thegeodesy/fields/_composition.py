"""Fixed linear combinations on one set of dated supports."""

from collections.abc import Mapping, Set
from dataclasses import replace
from math import fsum, isfinite
from numbers import Real

import numpy as np
from scipy.sparse import csr_matrix

from thegeodesy.metrology import Quantity

from ._components import TensorSamples, VectorSamples, _common_axes
from ._derivatives import ScalarDerivatives, VectorDerivatives
from ._scalar import ScalarSamples


def _sum_responses(parts):
    if len(parts) == 1:
        return parts[0]
    if any(p.shape != parts[0].shape for p in parts):
        raise ValueError("Incompatible source basis dimensions")
    if len(parts) == 2:
        return parts[0] + parts[1]
    # Group only occupied entries of this shared error basis. Compensate
    # large cancelling contributions without densifying source matrices.
    entries = {}
    for part in parts:
        m = part.tocoo()
        for i, j, x in zip(m.row, m.col, m.data, strict=True):
            entries.setdefault((i, j), []).append(x)
    if not entries:
        return csr_matrix(parts[0].shape)
    rows, cols = zip(*entries, strict=True)
    return csr_matrix(
        ([fsum(v) for v in entries.values()], (rows, cols)), shape=parts[0].shape
    )


def _combine_rows(rows, weights):
    first = rows[0]
    unit = first.values.nominal.units
    terms = []
    for row, w in zip(rows, weights, strict=True):
        if row.mask != first.mask:
            raise ValueError("Use one mask for all fields")
        v = row.values.nominal
        if (v - v).units != v.units:
            raise ValueError("Supply field values in linear units")
        q = row.values.to(unit)
        term = q if w == 1 else q * w
        terms.append(term)
    if len(terms) <= 2:
        return replace(
            first, values=terms[0] if len(terms) == 1 else terms[0] + terms[1]
        )

    values = [q.nominal.magnitude for q in terms]
    nominal = np.asarray([fsum(x) for x in zip(*values, strict=True)]) * unit
    inputs = {}
    for term in terms:
        for source, matrix in term.responses.items():
            inputs.setdefault(source, []).append(matrix)
    total = Quantity.from_responses(
        nominal, {s: _sum_responses(ms) for s, ms in inputs.items()}
    )
    return replace(first, values=total)


def _sum(samples, weights):
    first = samples[0]
    if any(sample.sites is not first.sites for sample in samples):
        raise ValueError("Use the same dated site collection")
    if isinstance(first, ScalarSamples):
        return replace(first, rows=_combine_rows([s.rows for s in samples], weights))
    axes = _common_axes(*samples)
    parts = zip(*(s.components for s in samples), strict=True)
    return replace(
        first,
        components=tuple(_combine_rows(rows, weights) for rows in parts),
        _axes=axes,
    )


def _available(derivatives, weights):
    active = [(d, w) for d, w in zip(derivatives, weights, strict=True) if w != 0]
    if not active or any(d is None for d, _ in active):
        return None
    values, w = zip(*active, strict=True)
    return _sum(values, w)


def combine(*samples, weights=None):
    """Scale and add fields at identical dated locations.

    Parameters
    ----------
    *samples : ScalarSamples, VectorSamples, TensorSamples, ScalarDerivatives or VectorDerivatives
        One or more objects of the same type with the same FieldSites
        instance, mask and component frame. Known rotations from body
        axes must agree at each site. Evaluate all models on that
        collection first. Units must be linear and convertible.
    weights : sequence of float, optional
        Exact finite dimensionless factors in input order. Defaults to
        one for each input. Use (1, -1) for a residual.

    Returns
    -------
    ScalarSamples, VectorSamples, TensorSamples, ScalarDerivatives or VectorDerivatives
        Weighted sum in the first sample's units, retaining signs and
        correlations. A derivative is available if there is at least one
        nonzero term and all nonzero terms supply it. Derivative units
        follow the first nonzero term.

    Raises
    ------
    TypeError, ValueError
        For incompatible samples, missing terms or invalid weights.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.fields import FieldSites
    >>> from thegeodesy.geometry import Ellipsoid, Position, Site
    >>> from thegeodesy.referencing import Epoch
    >>> e = Ellipsoid("sphere", "test", 6*u.km, 0)
    >>> p = Position([6,0,0]*u.km,e,"F",Epoch(2451545,scale="tt"))
    >>> s = FieldSites({"a":Site("A",p)})
    >>> f = ScalarSamples(s, ObservationVector(s.ids,s.radii))
    >>> combine(f, weights=(-0.5,)).rows.values.nominal.m_as(u.km).tolist()
    [-3.0]
    """
    if not samples:
        raise ValueError("Supply at least one field")
    first = samples[0]
    if not isinstance(
        first,
        ScalarSamples
        | VectorSamples
        | TensorSamples
        | ScalarDerivatives
        | VectorDerivatives,
    ) or any(type(s) is not type(first) for s in samples):
        raise TypeError("Supply samples of the same type")
    if weights is None:
        weights = (1.0,) * len(samples)
    if (
        isinstance(weights, Mapping | Set | bytes | bytearray | str)
        or np.ma.isMaskedArray(weights)
        or hasattr(weights, "units")
    ):
        raise TypeError("Supply ordered unmasked numerical weights")
    weights = tuple(weights)
    if len(weights) != len(samples) or any(
        not isinstance(w, Real) or isinstance(w, bool) or not isfinite(w)
        for w in weights
    ):
        raise ValueError("Expected one finite real coefficient per field")
    weights = tuple(map(float, weights))
    if isinstance(first, ScalarDerivatives | VectorDerivatives):
        values = _sum([s.samples for s in samples], weights)
        if isinstance(first, ScalarDerivatives):
            return ScalarDerivatives(
                values,
                _available([s.gradient for s in samples], weights),
                _available([s.hessian for s in samples], weights),
            )
        return VectorDerivatives(
            values, _available([s.jacobian for s in samples], weights)
        )
    return _sum(samples, weights)
