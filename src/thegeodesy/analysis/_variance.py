"""Error contrasts for variance components in a linear observation model.

Generalised from the gMeterPy variance design under the MIT licence.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd, sumprod

import numpy as np
import pint
from scipy.linalg import norm, null_space, qr

from ._constraints import _modes
from ._linear import _EPS, _array, _column_norms


@dataclass(frozen=True, slots=True, eq=False)
class VarianceDesign:
    """Identifiability of p variance components from n ordered observations.

    Attributes
    ----------
    labels, units : tuple
        Component names and coefficient units in mapping order. An additive
        variance has squared observation units and a multiplier has unit one.
    observation_unit : pint.Unit
        Common unit of the supplied observations.
    functional_rank, rank : int
        Column-scaled rank of the mean design and number of independent
        combinations of variance coefficients after projection, respectively.
    contrasts : ndarray of shape (r, n)
        Orthonormal rows K spanning the common stochastic support of the
        error contrasts. The remaining n - functional_rank - r contrasts
        are deterministic and have been checked against the observations.
    projected_observations : ndarray of shape (r,)
        K y in observation units.
    projected_fixed : ndarray of shape (r, r)
        Known covariance on the support in squared observation units.
    projected : ndarray of shape (p, r, r)
        Projected component shapes in squared observation units per unit
        of the respective coefficient.
    combinations, ambiguities : ndarray of shape (rank, p) and (p - rank, p)
        Row bases for estimable linear combinations and for changes to the
        coefficients that leave the contrast covariance unchanged. Both use
        numerical coefficients in ``units``, with each row scaled to length
        one. The bases can rotate or change sign and need not be orthogonal
        after conversion back to the supplied scales.
    """

    labels: tuple
    units: tuple[pint.Unit, ...]
    observation_unit: pint.Unit
    functional_rank: int
    rank: int
    contrasts: np.ndarray
    projected_observations: np.ndarray
    projected_fixed: np.ndarray
    projected: np.ndarray
    combinations: np.ndarray
    ambiguities: np.ndarray
    _scales: np.ndarray = field(repr=False)
    _scaled_null: np.ndarray = field(repr=False)

    @property
    def unresolved(self):
        """Return the labels of coefficients that cannot be isolated."""
        return tuple(key for key in self.labels if not self.estimable({key: 1}))

    def estimable(self, coefficients):
        """Check whether a linear combination is determined by the contrasts.

        Parameters
        ----------
        coefficients : mapping
            Finite real weights by label, in a common target unit per unit
            of each coefficient. Omitted labels have weight zero.

        Returns
        -------
        bool
            True when the weights cancel every ambiguous direction.

        Raises
        ------
        TypeError, ValueError
            For unknown labels or invalid weights.
        FloatingPointError
            If the scaled weights overflow or underflow. Change units
            or rescale the combination.

        Notes
        -----
        Test each ambiguity in scaled coordinates. Allow 64 times binary64
        epsilon times max(n, p) times the sum of absolute products
        in that relation. An unrelated weight cannot enlarge
        the rounding allowance.
        """
        if not isinstance(coefficients, Mapping) or set(coefficients).difference(
            self.labels
        ):
            raise ValueError("Supply weights by known component label")
        weights = np.array(
            [
                _array(coefficients.get(key, 0), "weight", (0,)).item()
                for key in self.labels
            ]
        )
        if self.rank == len(self.labels):
            return True

        # If columns are divided by s, coefficients become s * theta.
        # To keep the same combination, divide its weights by s.
        with np.errstate(over="raise", under="raise", invalid="raise"):
            scaled = weights / self._scales
            tol = 64 * _EPS * max(self.contrasts.shape[1], len(self.labels))
            bound = tol * (abs(self._scaled_null) @ abs(scaled))
            return bool(np.all(abs(self._scaled_null @ scaled) <= bound))


def _covariance_scale(value, unit):
    """Convert after differencing. Preserve the angular power omitted by Pint."""
    from thegeodesy.metrology import magnitude_in, u
    from thegeodesy.metrology._quantity import _increment

    if not isinstance(value, u.Quantity):
        raise TypeError("Supply covariance in squared observation units")
    _increment(value.units)
    source = u.Quantity(1.0, value.units)
    factor = float(magnitude_in(source, unit**2))
    base = u.Quantity(1, unit).to_base_units().units
    if source.to_base_units().units != base**2:
        raise ValueError("Expected covariance in squared observation units")
    return factor


def _primitive_columns(columns):
    """Give exactly proportional binary64 columns identical significands."""
    # All denominators are powers of two. Remove the common factor of the
    # numerators, then move the leading power of two to a common position.
    divisors = np.array(
        [gcd(*(v.as_integer_ratio()[0] for v in col)) or 1 for col in columns.T],
        dtype=float,
    )
    primitive = columns / divisors
    powers = np.frexp(np.max(abs(primitive), axis=0))[1]
    return np.ldexp(primitive, -powers), divisors, powers


def _integers(values):
    """Represent the supplied binary64 array over one power-of-two denominator."""
    ratios = [v.as_integer_ratio() for v in values.flat]
    denominator = max(d for _, d in ratios)
    entries = [v * (denominator // d) for v, d in ratios]
    return np.array(entries, dtype=object).reshape(values.shape), denominator


def _mean_transform(x, k):
    """Eliminate the selected mean rank with exact binary64 input ratios."""
    rank = len(x) - len(k)
    if not len(k) or not rank:
        return None

    # Write the row transform as I + W Eᵀ / p, where Eᵀ selects pivot
    # rows. Apply the same fraction-free elimination to the design and
    # the columns of W. The entries are minors of the augmented matrix,
    # so division by the previous pivot is exact.
    remaining, _ = _integers(x)
    m = x.shape[1]
    rows = []
    previous = 1
    for _ in range(rank):
        design = remaining[:, :m]
        pivot, col = np.unravel_index(abs(design).argmax(), design.shape)
        direction = design[:, col]
        scale = direction[pivot]
        difference = scale * remaining - np.outer(direction, remaining[pivot])
        remaining = np.column_stack((difference // previous, -direction))
        rows.append(pivot)
        previous = scale
    return previous, remaining[:, m:], rows


def _reduce(value, transform):
    """Round once, after removing fitted terms from a data or response vector."""
    if transform is None:
        return value
    scale, weights, rows = transform
    entries, denominator = _integers(value)
    numerator = scale * entries + weights @ entries[rows]
    return np.asarray(numerator / (denominator * scale), dtype=float)


def _reduce_matrix(value, transform):
    """Apply the exact row transform on both axes before orthogonal projection."""
    entries, denominator = _integers(value)
    if transform is None:
        return value, value, (entries, denominator)
    scale, weights, rows = transform
    left = scale * entries + weights @ entries[rows]
    numerator = scale * left + left[:, rows] @ weights.T

    # Retain a power-of-two scale for the support calculation. Dividing
    # by an arbitrary common factor can obscure exact shared directions.
    power = abs(numerator).max().bit_length()
    raw = np.asarray(numerator / (1 << power), dtype=float)
    denominator *= scale**2
    reduced = np.asarray(numerator / denominator, dtype=float)
    return reduced, raw, (numerator, denominator)


def _project(matrix, k, transform, name, common):
    """Validate the original covariance even if the design removes it."""
    n = k.shape[1]
    matrix = _array(matrix, name, (2,))
    if matrix.shape != (n, n):
        raise ValueError(f"Expected {name} of shape ({n}, {n}) in observation order")
    try:
        _modes(matrix, allow_singular=True)
    except ValueError as exc:
        raise ValueError(f"Expected symmetric positive semidefinite {name}") from exc
    if not len(k):
        return np.empty((0, 0)), None, matrix

    symmetric = (matrix + matrix.T) / 2
    if common:
        # Cov(y_i, y_j - y_i) retains all pairwise differences for the
        # resolution check. Subtracting one constant
        # per row leaves K Q Kᵀ unchanged because K annihilates ones.
        matrix = symmetric - symmetric.diagonal()[:, None]
    resolution = 2 * np.spacing(np.max(abs(matrix)))
    # A rank-one covariance obeys Q_ij Q_pp = Q_ip Q_pj. Check this
    # after power-of-two scaling and remove fitted terms on the original
    # pivot row, before dividing by a possibly irrational square root.
    anchor = symmetric.diagonal().argmax()
    pivot = symmetric[anchor, anchor]
    scaled = np.ldexp(symmetric, -np.frexp(pivot)[1])
    row = scaled[anchor]
    reduced, raw, exact = _reduce_matrix(symmetric, transform)
    if pivot > 0 and np.array_equal(row[anchor] * scaled, np.outer(row, row)):
        response = _reduce(symmetric[anchor], transform) / np.sqrt(pivot)
        symmetric = np.outer(response, response)
        raw = symmetric
        effect = k @ response
        projected = np.outer(effect, effect)
    else:
        symmetric = reduced
        projected = k @ symmetric @ k.T
    projected = (projected + projected.T) / 2
    tol = max(resolution, 16 * n * _EPS * norm(symmetric.ravel()))
    if norm(projected.ravel()) <= tol:
        zero = np.zeros_like(matrix)
        return np.zeros_like(projected), (np.zeros_like(matrix, dtype=object), 1), zero
    # Differencing can expose indefiniteness unresolved at the original scale.
    values, axes = np.linalg.eigh(projected)
    if values[0] < -tol:
        raise ValueError(f"Expected positive semidefinite {name} on contrasts")
    if values[0] < 0:
        projected = (axes * np.maximum(values, 0)) @ axes.T
    return projected, exact, raw


def _range_basis(k, native, count):
    """Separate weak directions before rounding the orthogonal projection."""
    # After eliminating the mean the nonzero rows are coordinates for the
    # contrast space. Its stochastic range is spanned by the columns of
    # the reduced covariance matrices. Select independent columns before
    # multiplying by K, so that common contributions can cancel exactly.
    columns = np.hstack([np.ldexp(a, -np.frexp(np.max(abs(a)))[1]) for a in native])
    _, _, order = qr(columns, mode="economic", pivoting=True)
    directions = columns[:, order[:count]].copy()
    for j in range(count):
        v = directions[:, j]
        pivot = abs(v).argmax()
        if not v[pivot]:
            return None
        v[:] = np.ldexp(v, -np.frexp(v[pivot])[1])
        # Accumulate the products before rounding their difference. Large
        # components shared by two columns can hide a weak direction.
        leading = v[pivot].item()
        for col in directions[:, j + 1 :].T:
            weights = (leading, -col[pivot].item())
            col[:] = [
                sumprod(row, weights)
                for row in zip(col.tolist(), v.tolist(), strict=True)
            ]
    return qr(k @ directions, mode="full")[0]


def _support(k, y, parts, native):
    """Determine the joint range from factors, without squaring conditioning."""
    n = len(y)
    if not len(k):
        return k, parts
    factors = []
    for part in parts:
        values, axes = np.linalg.eigh(part)
        active = values > n * _EPS * values[-1]
        factors.append(axes[:, active] * np.sqrt(values[active] / (norm(values) or 1)))
    sources = np.hstack(factors)
    axes, singular, _ = np.linalg.svd(sources, full_matrices=sources.shape[1] < len(k))
    largest = singular.max(initial=0)
    count = np.count_nonzero(singular > np.sqrt(16 * n * _EPS) * largest)
    if count == len(k):
        return k, parts
    observations = k @ y
    amplitudes = (axes[:, :count].T @ observations) / singular[:count]
    if count:
        refined = _range_basis(k, native, count)
        if (
            refined is not None
            and norm(refined[:, count:].T @ sources) <= np.sqrt(16 * n * _EPS) * largest
        ):
            axes = refined
    basis = axes[:, :count]
    # The stronger the cancellation between signed responses, the larger
    # the source vector required to produce these particular observations.
    scale = max(norm(observations), largest * norm(amplitudes))
    if norm(axes[:, count:].T @ observations) > 32 * n * _EPS * scale:
        raise ValueError("Inconsistent deterministic observation contrast")
    return basis.T @ k, basis.T @ parts @ basis


def _exact_links(shapes, norms, order, rank, links):
    """Replace numerical links by identities on the exact error contrasts."""
    # Each column is the vectorised, differenced covariance before its
    # division and conversion to binary64. Remove common factors first.
    columns = []
    factors = []
    for index in order:
        numerator, denominator = shapes[index]
        column = numerator.ravel()
        common = gcd(*column) or 1
        columns.append(column // common)
        factors.append(Fraction(common, denominator) / Fraction(float(norms[index])))

    # Fraction-free elimination, retaining the rows already solved.
    # Every pivot column ends with the same diagonal value. A zero
    # residual on *every* other entry certifies the relation exactly.
    system = np.column_stack(columns)
    rows = []
    previous = 1
    for i in range(rank):
        column = system[:, i]
        candidates = abs(column)
        candidates[rows] = 0
        row = candidates.argmax()
        if not candidates[row]:
            return
        pivot = column[row]
        difference = pivot * system - np.outer(column, system[row])
        difference[row] = previous * system[row]
        system = difference // previous
        rows.append(row)
        previous = pivot

    solved = system[rows, rank:]
    system[rows] = 0
    for j, residual in enumerate(system[:, rank:].T):
        if not residual.any():
            for i in range(rank):
                ratio = Fraction(solved[i, j], previous)
                links[i, j] = float(ratio * factors[rank + j] / factors[i])


def _component_spaces(projected, exact, conversion, n):
    """Scale the covariance columns, then undo the scaling on both bases."""
    p = len(projected)
    columns = projected.reshape(p, -1).T
    norms = _column_norms(columns)
    scaled = columns / norms
    scales = np.where(columns.any(axis=0), norms * conversion, 1.0)
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.count_nonzero(singular > 16 * n * _EPS * singular.max(initial=0)))
    if rank == 0 or rank == p:
        axes = np.eye(p)
        return axes[:rank], axes[rank:], scales, axes[rank:].copy()

    # Numerical dependencies can also result from the stated rank
    # cutoff. Replace the least-squares solution only when all covariance
    # entries agree exactly before orthogonal rotation and rounding.
    _, _, order = qr(scaled, mode="economic", pivoting=True)
    independent = scaled[:, order[:rank]]
    targets = scaled[:, order[rank:]]
    links = np.linalg.lstsq(independent, targets, rcond=None)[0]
    _exact_links(exact, norms, order, rank, links)
    combinations = np.empty((rank, p))
    combinations[:, order] = np.hstack((np.eye(rank), links))
    null = np.empty((p - rank, p))
    null[:, order] = np.hstack((-links.T, np.eye(p - rank)))

    combinations *= scales
    ambiguities = null / scales
    for basis in (combinations, ambiguities):
        basis /= np.hypot.reduce(basis, axis=1, keepdims=True)
    return combinations, ambiguities, scales, null


@np.errstate(over="raise", divide="raise", invalid="raise")
def variance_design(design, observations, components, *, fixed=None):
    """Identify variance components distinguishable after removing a linear mean.

    Parameters
    ----------
    design : array_like of shape (n, m)
        Finite real design X in observation units per parameter unit.
        Dependent columns are allowed. For a known mean, supply residuals
        and zero columns. Eliminate parameter constraints first.
    observations : pint.Quantity of shape (n,)
        Finite observations y in a common linear unit from the shared
        registry. Use the same row order for X and both axes of each matrix.
    components : mapping
        Names to finite symmetric positive semidefinite (n, n) shapes.
        A bare array or unitless ratio multiplies an unknown variance in
        squared observation units. A covariance quantity with physical
        units multiplies an unknown dimensionless factor. Supply each
        contribution once.
    fixed : pint.Quantity of shape (n, n), optional
        Known symmetric positive semidefinite covariance in compatible
        squared linear units, excluding the named contributions. Defaults
        to zero.

    Returns
    -------
    VarianceDesign
        Projected data, support, ranks and coefficient spaces. This is a
        structural check. It neither fits variances nor assesses precision.

    Raises
    ------
    TypeError, ValueError
        For invalid arrays, units, names or covariance, or observations
        inconsistent with an exact contrast.
    FloatingPointError
        If the calculation overflows or covariance conversion loses
        a nonzero entry to underflow. Rescale the inputs.

    Notes
    -----
    For E[y] = X b and covariance C = C₀ + Σ θᵢ Qᵢ, take orthonormal
    contrast rows K with K X = 0. Then E[(K y)(K y)ᵀ] = K C Kᵀ. Stack
    each K Qᵢ Kᵀ as a column of A. A combination of θ is estimable if
    its weights lie in the row space of A [1]_. Here K corresponds to
    Bᵀ in [1]_. Using all entries preserves the Frobenius norm and leaves
    the row space unchanged. The fixed part contributes no column to A.

    With binary64 epsilon e, use relative singular value cutoffs of
    max(n, m) e for X and 16 n e for A after scaling nonzero columns
    to unit length. Subtract fitted columns from y and from both axes
    of each shape in its original units. This leaves K y and K Qᵢ Kᵀ
    unchanged since K X = 0. For an exact outer product, difference the
    signed response itself. Treat a projection as zero up to 16 n e
    times the differenced Frobenius norm or two spacings at the largest
    original entry, whichever is larger. With a fitted level, measure
    this spacing after subtracting each diagonal entry from its row.

    After choosing the mean rank, eliminate the fitted columns with
    integer arithmetic on the exact ratios of the binary64 inputs.
    This preserves implicit levels and small differences in the presence
    of large cancelling terms. Round the resulting vectors and covariance
    matrices back to binary64 for orthogonal projection.

    For positive semidefinite matrices the range of their sum is the
    joint span of their factors. Normalise each nonzero projection,
    including the fixed part, to unit Frobenius norm. Form square roots
    from eigenvalues above n e times each largest eigenvalue. Stack the
    factors horizontally as F. Retain singular values above sqrt(16 n e)
    times the largest. This tests support without forming F Fᵀ. For a
    deficient support, refine its basis using independent columns of the
    differenced covariances before orthogonal projection. Retain this
    basis only if it spans the factors to the same cutoff.

    Check the norm of discarded observation contrasts against 32 n e
    times the larger of the contrast norm and ||F||₂ ||z||₂. Here z is
    the minimum-norm source vector reproducing the retained contrasts.
    The second term allows for cancellation between correlated responses.

    Use pivoted QR to select independent component columns. Check
    dependencies using integer covariance numerators before rotation
    into K. For each exact relation restore the column scales and unit
    factors. Otherwise retain the least-squares relation on the support.
    Nearly dependent shapes or an ill-conditioned mean can make rank and
    estimability sensitive to input rounding. Use this dense calculation
    for small systems.

    References
    ----------
    .. [1] Teunissen, P. J. G. and Amiri-Simkooei, A. R. (2008).
       Least-squares variance component estimation. Journal of Geodesy
       82, 65-82, sections 2.1 and 3.3, equations (1)-(5).
       https://doi.org/10.1007/s00190-007-0157-x

    Examples
    --------
    Four synthetic heights share a common offset. Differences remove
    that offset and reveal only the sum of two independent variances.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import variance_design
    >>> shapes = {"a": np.eye(4), "b": np.eye(4), "offset": np.ones((4, 4))}
    >>> d = variance_design(np.ones((4, 1)), [4, 7, 5, 6] * u.mm, shapes)
    >>> d.functional_rank, d.rank, d.contrasts.shape
    (1, 1, (3, 4))
    >>> d.estimable({"a": 1, "b": 1}), d.estimable({"a": 1})
    (True, False)
    """
    # Metrology imports the numerical analysis routines during initialisation.
    from thegeodesy.metrology import magnitude_in, u
    from thegeodesy.metrology._quantity import _increment

    x = _array(design, "design", (2,), allow_empty=True)
    if not isinstance(observations, u.Quantity):
        raise TypeError("Supply ordered observations with units")
    y = _array(observations.magnitude, "observations", (1,))
    unit = observations.units
    if _increment(unit) != unit:
        raise ValueError("Use linear measurement units")
    n = len(y)
    if len(x) != n:
        raise ValueError("Supply one design row per observation")
    if not isinstance(components, Mapping) or not components:
        raise ValueError("Supply named variance components")

    x, _, _ = _primitive_columns(x)
    k = null_space((x / _column_norms(x)).T).T
    functional_rank = n - len(k)
    transform = _mean_transform(x, k)
    # A common level cancels exactly if every transformed row sums to zero.
    common = False
    if transform is not None:
        scale, weights, _ = transform
        common = not (scale + weights.sum(axis=1)).any()
    y = _reduce(y, transform)
    if fixed is None:
        parts = [np.zeros((len(k), len(k)))]
        known_native = np.zeros((n, n))
        scales = [1.0]
    else:
        scales = [_covariance_scale(fixed, unit)]
        known, _, known_native = _project(
            fixed.magnitude, k, transform, "fixed covariance", common
        )
        parts = [known]

    exact = []
    support = [known_native]
    units = []
    for name, shape in components.items():
        if name is None or (isinstance(name, str) and not name.strip()):
            raise ValueError("Supply non-blank component names")
        coefficient_unit = unit**2
        scale = 1.0
        if isinstance(shape, u.Quantity):
            _increment(shape.units)
            source = u.Quantity(1.0, shape.units)
            if source.unitless:
                scale = float(magnitude_in(source, u.dimensionless))
            else:
                scale = _covariance_scale(shape, unit)
                coefficient_unit = u.dimensionless
            shape = shape.magnitude
        units.append(coefficient_unit)
        part, native, raw = _project(shape, k, transform, f"component {name!r}", common)
        support.append(raw)
        parts.append(part)
        exact.append(native)
        scales.append(scale)

    k, projected = _support(k, y, np.stack(parts), support)
    conversion = np.asarray(scales)
    converted = projected * conversion[:, None, None]
    if np.any((projected != 0) & (converted == 0)):
        raise FloatingPointError("Covariance conversion underflow. Rescale the inputs")
    combinations, ambiguities, scales, scaled_null = _component_spaces(
        projected[1:], exact, conversion[1:], n
    )
    return VarianceDesign(
        labels=tuple(components),
        units=tuple(units),
        observation_unit=unit,
        functional_rank=functional_rank,
        rank=len(combinations),
        contrasts=k,
        projected_observations=k @ y,
        projected_fixed=converted[0],
        projected=converted[1:],
        combinations=combinations,
        ambiguities=ambiguities,
        _scales=scales,
        _scaled_null=scaled_null,
    )
