"""Inspect unweighted linear designs in the caller's parameter coordinates."""

import decimal
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
from scipy.linalg import qr
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from ._linear import _array, _rank_tolerance, _scaled_svd


@dataclass(frozen=True)
class Design:
    """Numerical subspaces for p parameters at rank r.

    Attributes
    ----------
    column_scales : ndarray of shape (p,)
        Euclidean column norms, with divisor one for a zero column.
    rank : int
        Number of retained singular values after column scaling.
    contrasts : ndarray of shape (r, p)
        Rows spanning the estimable linear functionals.
    null_space : ndarray of shape (p, p - r)
        Columns spanning unresolved parameter displacements. Neither
        basis is generally orthonormal in the original coordinates.
    """

    column_scales: np.ndarray
    rank: int
    contrasts: np.ndarray
    null_space: np.ndarray


def _scale_columns(design):
    """Keep the two norm factors separate until reporting column scales."""
    peak = np.abs(design).max(axis=0)
    peak[peak == 0] = 1
    scaled = design / peak
    lengths = np.linalg.norm(scaled, axis=0)
    lengths[lengths == 0] = 1
    with np.errstate(over="ignore", under="ignore"):
        scales = peak * lengths
    if not np.isfinite(scales).all():
        raise ValueError("Expected finite positive column scales")
    return scaled, peak, lengths, scales


def _directions(rows, peak, lengths, *, inverse=False):
    """Apply the norm factors without losing a direction at either limit."""
    values, powers = np.frexp(rows)
    factors, shifts = np.frexp(peak)
    factors *= lengths
    if inverse:
        values /= factors
        powers -= shifts
    else:
        values *= factors
        powers += shifts

    # Prefer unit-sized rows. Shift further only when a small component
    # would otherwise lose precision in the subnormal range.
    values, adjustment = np.frexp(values)
    powers += adjustment
    limits = np.finfo(float)
    largest = powers.max(axis=1, where=rows != 0, initial=np.iinfo(powers.dtype).min)
    smallest = powers.min(axis=1, where=rows != 0, initial=np.iinfo(powers.dtype).max)
    shift = np.maximum(1 - largest, limits.minexp + 1 - smallest)
    if np.any(largest + shift > limits.maxexp):
        raise ValueError("Cannot represent basis in original coordinates")
    return np.ldexp(values, powers + shift[:, None])


def _normal_row(row):
    """Keep every nonzero rational component normal when rounding to float."""
    smallest = min(abs(x) for x in row if x)
    limits = np.finfo(float)
    shift = max(
        0,
        smallest.denominator.bit_length()
        - smallest.numerator.bit_length()
        + limits.minexp,
    )
    if smallest * (1 << shift) < limits.tiny:
        shift += 1
    try:
        return [float(x * (1 << shift)) for x in row]
    except OverflowError as exc:
        raise ValueError("Cannot represent basis in original coordinates") from exc


def _exact_bases(a, rank):
    """Reduce the input rows exactly, declining any mismatch with the SVD rank."""
    width = a.shape[1]
    if rank == width:
        return np.eye(width), np.empty((width, 0))

    rows = [list(map(Fraction, row)) for row in a]
    pivots = []
    free = list(range(width))
    for k in range(rank):
        # Complete pivoting bounds the multipliers. Exact arithmetic keeps
        # cancellations exact even across widely differing column units.
        i, j = max(
            ((i, j) for i in range(k, len(rows)) for j in free),
            key=lambda ij: abs(rows[ij[0]][ij[1]]),
        )
        pivot = rows[i][j]
        if not pivot:
            return None
        rows[i], rows[k] = rows[k], rows[i]
        rows[k] = [x / pivot for x in rows[k]]
        for index, row in enumerate(rows):
            if index != k and row[j]:
                rows[index] = [
                    x - row[j] * y for x, y in zip(row, rows[k], strict=True)
                ]
        pivots.append(j)
        free.remove(j)

    if any(any(row) for row in rows[rank:]):
        return None

    # In pivot/free order the reduced rows are [I B], so [-B; I]
    # supplies independent null columns without another decomposition.
    contrasts = np.array([_normal_row(row) for row in rows[:rank]]).reshape(rank, width)
    null = []
    for j in free:
        column = [Fraction(0)] * width
        column[j] = Fraction(1)
        for i, pivot_index in enumerate(pivots):
            column[pivot_index] = -rows[i][j]
        null.append(_normal_row(column))
    return contrasts, np.array(null).T


def _jacobi_rows(gram, threshold):
    """Diagonalise a symmetric Decimal matrix by cyclic plane rotations."""
    width = len(gram)
    rows = np.eye(width, dtype=int).astype(object)
    while True:
        changed = False
        for i in range(width):
            for j in range(i + 1, width):
                cross = gram[i, j]
                if abs(cross) <= threshold:
                    continue
                changed = True
                # Choose the smaller rotation, avoiding cancellation.
                tau = (gram[j, j] - gram[i, i]) / (2 * cross)
                tangent = 1 / (abs(tau) + (1 + tau * tau).sqrt())
                if tau < 0:
                    tangent = -tangent
                cosine = 1 / (1 + tangent * tangent).sqrt()
                sine = tangent * cosine
                for matrix in (gram, rows):
                    x, y = matrix[i], matrix[j]
                    matrix[i], matrix[j] = cosine * x - sine * y, sine * x + cosine * y
                x, y = gram[:, i], gram[:, j]
                gram[:, i], gram[:, j] = cosine * x - sine * y, sine * x + cosine * y
                gram[i, j] = gram[j, i] = Decimal(0)
        if not changed:
            return rows[np.argsort(gram.diagonal())[::-1]]


def _truncated_bases(a, rank, spread):
    """Resolve retained rows before mapping them through disparate units."""
    # Form dot products exactly, including cancellation between input rows.
    data = np.vectorize(Fraction, otypes=[object])(a)
    products = data.T @ data
    # Allow for the coordinate spread, squared binary64 singular values
    # near the default cutoff and guard digits for rotations and reduction.
    # Specify every field so neither caller settings nor DefaultContext
    # can change the approximation or trap ordinary rounding.
    context = decimal.Context(
        prec=spread + 80,
        rounding=decimal.ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
    )
    with localcontext(context):
        gram = np.array(
            [[Decimal(x.numerator) / x.denominator for x in row] for row in products]
        )
        norms = np.array([x.sqrt() or Decimal(1) for x in gram.diagonal()])
        gram /= np.outer(norms, norms)
        rows = _jacobi_rows(gram, Decimal(1).scaleb(10 - context.prec))
        # Complete pivoting after conversion keeps the retained rows independent
        # and gives their annihilator without dividing noisy vectors by norms.
        return _exact_bases(rows[:rank] * norms, rank)


def inspect_design(design, *, rcond=None):
    """Find estimable contrasts and null directions before fitting.

    Parameters
    ----------
    design : array_like of shape (n, p)
        Finite real coefficients mapping parameter increments to predicted
        increments. Use common row units and one unit per parameter.
        Both dimensions must be positive. No frame or epoch is assumed.
    rcond : float, optional
        Relative threshold strictly between zero and one, defaulting to
        machine epsilon times max(n, p). Retain singular values strictly
        above rcond times the larger of one and the largest scaled value.

    Returns
    -------
    Design
        Unweighted rank and bases in input column order, without a datum.

    Raises
    ------
    ValueError
        For empty, non-finite or incorrectly shaped designs, invalid tolerance,
        or scales or basis components outside the supported floating-point range.
    TypeError
        For non-real coefficients.

    Notes
    -----
    With diagonal divisors D, the scaled design acts on D x. Hence retained
    right singular rows multiply D to give contrasts on x, while discarded
    right singular vectors divide by D to give displacements in x.
    When exact elimination confirms the scaled rank, the same spaces
    are constructed directly from the input rows to avoid amplifying
    round-off in singular vectors. Full column rank gives the entire
    contrast space. Numerical truncation keeps the scaled SVD rank.
    For widely differing column norms, higher precision resolves the
    retained subspace before conversion to the original coordinates.
    Scaling uses the column maximum magnitude followed by the norm of
    the reduced column. Only the reported norms round to subnormal values.
    Each basis direction is rescaled by a power of two to keep its nonzero
    components in the normal floating-point range.
    A contrast is estimable if it annihilates the null space.

    Examples
    --------
    The second value minus the first leaves a common shift unresolved.

    >>> from thegeodesy.analysis.design import inspect_design
    >>> result = inspect_design([[-1, 1]])
    >>> result.rank, result.null_space.shape
    (1, (2, 1))
    """
    a = _array(design, "design", (2,))
    tol = _rank_tolerance(a, rcond)
    scaled, peak, lengths, scales = _scale_columns(a)
    # Only wide matrices need extra right singular vectors.
    _, _, right, rank = _scaled_svd(scaled, lengths, tol, full=a.shape[0] < a.shape[1])
    bases = _exact_bases(a, rank)
    if bases is not None:
        return Design(scales, rank, *bases)
    spread = np.ptp(np.log10(scales))
    if spread > 1:
        return Design(scales, rank, *_truncated_bases(a, rank, int(np.ceil(spread))))
    contrasts = _directions(right[:rank], peak, lengths)
    null = _directions(right[rank:], peak, lengths, inverse=True)
    return Design(scales, rank, contrasts, null.T)


@dataclass(frozen=True)
class Elimination:
    """Projection off the independent nuisance columns.

    Attributes
    ----------
    residual_design : ndarray of shape (n, t)
        Projected target coefficients in the original row units and order.
    targets : ndarray of shape (t,)
        Original target column indices in increasing order.
    pivots : ndarray of shape (p - t,)
        Original nuisance indices in pivot order, including dependent columns.
    rank : int
        Number of leading pivots used for projection.
    """

    residual_design: np.ndarray
    targets: np.ndarray
    pivots: np.ndarray
    rank: int


def _project_exact(columns, targets):
    """Project targets exactly onto the complement of the chosen span."""
    # Rounded QR entries can leak a large coefficient into an unrelated
    # weak row. Orthogonalise only the selected pivots in rational arithmetic.
    basis = []

    def residual(column):
        vector = list(map(Fraction, column))
        for direction, norm_squared in basis:
            coefficient = np.dot(direction, vector) / norm_squared
            vector = [
                x - coefficient * y for x, y in zip(vector, direction, strict=True)
            ]
        return vector

    for column in columns.T:
        direction = residual(column)
        norm_squared = np.dot(direction, direction)
        if norm_squared:
            basis.append((direction, norm_squared))
    for target in targets.T:
        target[:] = residual(target)
    return targets


def _components(columns):
    """Group selected columns and rows by non-zero incidence."""
    n, p = columns.shape
    rows, cols = np.nonzero(columns)
    graph = csr_array(
        (np.ones(rows.size, bool), (rows, n + cols)), shape=(n + p, n + p)
    )
    _, labels = connected_components(graph, directed=False)
    # Isolated rows have no pivot and keep their input coefficients.
    for label in np.unique(labels[n:]):
        yield np.flatnonzero(labels[:n] == label), np.flatnonzero(labels[n:] == label)


def eliminate_nuisance(design, nuisance, *, rcond=None):
    """Remove a nuisance span from the remaining columns by pivoted QR.

    Parameters
    ----------
    design : array_like of shape (n, p)
        Unweighted coefficients as for `inspect_design`.
    nuisance : iterable of int
        Distinct zero-based input columns. An empty selection does nothing.
    rcond : float, optional
        Rank threshold as for `inspect_design`, applied to the nuisance block.

    Returns
    -------
    Elimination
        Targets projected orthogonally off the selected pivot span.
        Round-off may leave small residuals for fully explained columns.

    Raises
    ------
    ValueError
        For duplicate or invalid indices, invalid design shape, non-finite
        coefficients, unrepresentable nuisance norms or invalid tolerance.
    TypeError
        For non-real design coefficients.

    Notes
    -----
    Start in increasing input index order. LAPACK pivots the scaled block
    by largest remaining column norm, taking the first current position
    on exact ties. Near ties can vary with floating-point rounding.
    Projection treats disconnected supports of the retained pivots
    independently. Within each group, rational arithmetic preserves
    cancellation across all selected directions. Only the final residual
    is rounded to floating point. This can be slow for large dense blocks.

    Examples
    --------
    >>> from thegeodesy.analysis.design import eliminate_nuisance
    >>> block = eliminate_nuisance([[1, 2], [0, 3]], [0])
    >>> block.residual_design.tolist()
    [[0.0], [3.0]]
    """
    a = _array(design, "design", (2,))
    indices = list(nuisance)
    if any(
        isinstance(i, bool)
        or not isinstance(i, (int, np.integer))
        or not 0 <= i < a.shape[1]
        for i in indices
    ) or len(set(indices)) != len(indices):
        raise ValueError("Expected distinct nuisance column indices")
    columns = np.array(sorted(indices), dtype=int)
    targets = np.delete(np.arange(a.shape[1]), columns)
    residual = a[:, targets]
    block = a[:, columns]
    tol = _rank_tolerance(block, rcond)
    if not indices:
        return Elimination(residual, targets, columns, 0)

    scaled, _, lengths, _ = _scale_columns(block)
    _, _, _, rank = _scaled_svd(scaled, lengths, tol)
    normalised = scaled / lengths
    _, _, order = qr(normalised, mode="economic", pivoting=True)
    if rank and targets.size:
        selected = order[:rank]
        for rows, local in _components(block[:, selected]):
            pivots = selected[local]
            index = np.ix_(rows, pivots)
            residual[rows] = _project_exact(block[index], residual[rows])
    return Elimination(residual, targets, columns[order], rank)
