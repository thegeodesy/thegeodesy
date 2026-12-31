"""Correlated differences of ordered scalar measurements.

Use real magnitudes in one common unit and its square for covariances.
Inputs must already share a datum and epoch where applicable. No coordinate
or time transformations are performed.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from math import ldexp, sqrt

import numpy as np
from scipy.stats import chi2

from ._linear import _EPS, _array


@dataclass(frozen=True, slots=True, eq=False)
class ContrastResult:
    """Statistics in the supplied row order.

    Attributes
    ----------
    whitened : ndarray
        Dimensionless forward solution using the lower Cholesky factor.
    quadratic : float
        Squared Euclidean length of the whitened differences.
    dof : int
        Number of independent rows, also the null degrees of freedom
        under the specified Gaussian model.
    probability : float or None
        Upper tail probability, absent for a working metric.
    """

    whitened: np.ndarray
    quadratic: float
    dof: int
    probability: float | None


def _contrast_covariance(matrix, count):
    if matrix.shape != (count, count):
        raise ValueError("Expected one covariance row and column per contrast")

    # Validate the supplied skew before averaging. A half-unit in the
    # subnormal range can still contribute a full-sized regression slope.
    variance = matrix.diagonal()
    if np.any(variance <= 0):
        raise ValueError("Expected positive definite observation covariance")
    exact = _rational(matrix)
    limit_squared = Fraction(8 * count * _EPS) ** 2
    for i in range(count):
        for j in range(i):
            skew = exact[i, j] - exact[j, i]
            if skew**2 > limit_squared * exact[i, i] * exact[j, j]:
                raise ValueError("Expected symmetric observation covariance")

    symmetric = (exact + exact.T) / 2
    if count == 2:
        # The eigenvalues are 1 ± |rho|. Compare their ratio before
        # rounding a correlation within half an ulp of the cutoff.
        cutoff = Fraction(count * _EPS)
        limit = (1 - cutoff) / (1 + cutoff)
        if symmetric[0, 1] ** 2 >= limit**2 * exact[0, 0] * exact[1, 1]:
            raise ValueError("Expected positive definite contrast covariance")
        return symmetric

    if count > 2 and not _above_cutoff(symmetric):
        raise ValueError(
            "Singular covariance. Expected positive definite observation covariance"
        )
    return symmetric


def _positive(matrix):
    """Test strict positivity by exact leading pivots, consuming the matrix."""
    try:
        _eliminate(matrix, np.zeros(len(matrix), dtype=object))
    except ValueError:
        return False
    return True


def _has_cutoff_pair(matrix, ratio):
    """Detect equality even when bisection cannot hit either eigenvalue."""
    # A = D^-1 S is similar to the correlation matrix. Build its
    # characteristic polynomial by the Faddeev-LeVerrier recurrence
    # and simultaneously evaluate it at ratio * A by Horner's rule.
    # A singular result means some eigenvalue is ratio times another,
    # which rules out strict separation of the extremes.
    a = matrix / matrix.diagonal()[:, None]
    scaled = ratio * a
    identity = np.eye(len(a), dtype=object)
    term = value = identity
    for degree in range(1, len(a) + 1):
        product = a @ term
        constant = (-product.trace() / degree) * identity
        term = product + constant
        value = scaled @ value + constant
    return not _positive(value.T @ value)


def _above_cutoff(matrix):
    """Compare correlation eigenvalues without rounding square roots."""
    count = len(matrix)
    ratio = Fraction(count * _EPS)
    diagonal = np.diag(matrix.diagonal())
    # The correlation has trace m. A single shifted test therefore
    # certifies most inputs. Congruence by sqrt(D) preserves definiteness.
    if _positive(matrix - (ratio * count) * diagonal):
        return True

    lower, upper = Fraction(1), Fraction(count)
    steps = 0
    while True:
        # Seek a shift strictly between lambda_max and lambda_min / ratio.
        shift = (lower + upper) / 2
        above_max = _positive(shift * diagonal - matrix)
        below_min_scaled = _positive(matrix - (ratio * shift) * diagonal)
        if above_max == below_min_scaled:
            return above_max
        if above_max:
            upper = shift
        else:
            lower = shift

        # Distinct endpoints eventually separate. Check for a shared
        # endpoint once, deferring the polynomial cost for ordinary cases.
        steps += 1
        if steps == 64 and _has_cutoff_pair(matrix, ratio):
            return False


def _standardise(value, square):
    """Recover a signed component from its exact square without losing scale."""
    if not value:
        return 0.0
    power = (square.numerator.bit_length() - square.denominator.bit_length()) // 2
    mantissa = square / Fraction(2) ** (2 * power)
    try:
        result = ldexp(sqrt(float(mantissa)), power)
    except OverflowError as exc:
        raise ValueError("Whitening exceeds floating point range") from exc
    if not result or not np.isfinite(result):
        raise ValueError("Whitening exceeds floating point range")
    return -result if value < 0 else result


def _whiten_contrasts(matrix, differences):
    rhs = _rational(differences)
    if matrix.ndim == 0:
        if matrix <= 0:
            raise ValueError("Expected positive definite observation covariance")
        forward, pivots = rhs, Fraction(float(matrix))
    else:
        covariance = _contrast_covariance(matrix, differences.size)
        # Forward elimination gives L^-1 d for the unit lower LDLᵀ factor.
        forward, pivots = _eliminate(covariance, rhs)

    # Individual squares can be below the subnormal range even when
    # their sum is representable. Round only after exact accumulation.
    squares = forward**2 / pivots
    try:
        quadratic = float(sum(squares))
    except OverflowError as exc:
        raise ValueError("Quadratic form exceeds floating point range") from exc
    if not quadratic and np.any(differences):
        raise ValueError("Quadratic form exceeds floating point range")
    return np.array(list(map(_standardise, forward, squares))), quadratic


def _survival(quadratic, rows):
    """Evaluate the Gaussian upper tail through the float64 subnormal range."""
    # Markov's inequality applied to exp(Q/4) bounds the tail by
    # 2**(rows/2) * exp(-quadratic/4). Avoid extreme exponents below.
    if quadratic > 4 * (800 + rows):
        return 0.0
    probability = float(chi2.sf(quadratic, rows))
    if probability >= 1e-300:
        return probability

    # Accumulate Q(a, x) by the upper incomplete gamma recurrence
    # (DLMF 8.8.2), retaining the exponential until the final rounding.
    with localcontext(Context(prec=50)):
        x = Decimal.from_float(quadratic) / 2
        if rows % 2:
            # Scaled erfc(sqrt(x)), DLMF 7.12.1. Here x > 680, so the
            # first omitted term bounds the series error by (24/680)**24.
            series = term = Decimal(1)
            for k in range(1, 24):
                term *= (1 - 2 * k) / (2 * x)
                series += term
            pi = Decimal("3.1415926535897932384626433832795028841971693993751")
            term = 1 / (pi * x).sqrt()
            total = term * series
            start = 3
        else:
            total = term = Decimal(1)
            start = 4

        for degrees in range(start, rows + 1, 2):
            term *= 2 * x / (degrees - 2)
            total += term
        return float(total * (-x).exp())


def correlated_contrasts(differences, *, covariance=None, metric=None):
    """Whiten signed differences and compute their quadratic form.

    Parameters
    ----------
    differences : array_like of shape (m,)
        Finite signed departures from zero. Reverse the corresponding
        covariance row and column when reversing a sign.
    covariance : array_like of shape (m, m), optional
        Known covariance in squared input units. Supplying this asserts
        centred Gaussian errors under the null and no fitted parameters.
    metric : array_like of shape (m, m) or scalar, optional
        Working covariance in the same units, or a common positive
        variance for equal weights. Supply exactly one model.

    Returns
    -------
    ContrastResult
        Whitened vector, quadratic form, row count and optional probability.

    Raises
    ------
    TypeError, ValueError
        For invalid, empty or singular inputs. The smallest correlation
        eigenvalue must exceed m times float64 epsilon times the largest.
        A quadratic form outside the floating point range raises ValueError.

    Notes
    -----
    Opposite entries may differ by at most 8 m float64 epsilons after
    scaling to correlations. Compare the squared skew exactly before
    scaling or averaging. Use their mean in the original units for
    the rank check and whitening. Test the spectral cutoff with exact
    rational shifts of the covariance diagonal. Retain exact means through forward
    elimination and sum the squared components before rounding.
    Gaussian tail probabilities can round to zero below the float64
    range. A working metric always leaves the probability undefined.

    Examples
    --------
    >>> result = correlated_contrasts([3, -4], metric=1)
    >>> result.quadratic, result.probability
    (25.0, None)
    """
    if (covariance is None) == (metric is None):
        raise ValueError("Supply either covariance or metric")
    d = _array(differences, "differences", (1,))
    matrix = (
        _array(covariance, "contrast covariance", (2,))
        if metric is None
        else _array(metric, "metric", (0, 2))
    )
    z, quadratic = _whiten_contrasts(matrix, d)
    probability = None if metric is not None else _survival(quadratic, d.size)
    return ContrastResult(z, quadratic, d.size, probability)


@dataclass(frozen=True, slots=True, eq=False)
class CommonLevel:
    """Minimum variance linear estimate of a shared level.

    Attributes
    ----------
    weights : ndarray
        Signed dimensionless coefficients in original observation order.
    value : float
        Estimated level in observation units.
    variance : float or None
        Squared observation units, or None for unresolved uncertainty.
    """

    weights: np.ndarray
    value: float
    variance: float | None


_rational = np.vectorize(Fraction, otypes=[object])


def _eliminate(matrix, rhs):
    """Eliminate in exact arithmetic, rejecting non-positive pivots."""
    result = rhs.copy()
    for i in range(len(rhs)):
        # A positive definite matrix has positive leading pivots.
        pivot = matrix[i, i]
        if pivot <= 0:
            raise ValueError("Expected positive definite contrast covariance")
        matrix[i, i + 1 :] /= pivot
        normalised = result[i] / pivot
        for j in range(i + 1, len(rhs)):
            multiplier = matrix[j, i]
            if multiplier:
                matrix[j, i + 1 :] -= multiplier * matrix[i, i + 1 :]
                result[j] -= multiplier * normalised
    return result, matrix.diagonal()


def _solve(matrix, rhs):
    forward, pivots = _eliminate(matrix, rhs)
    result = forward / pivots
    for i in reversed(range(len(rhs) - 1)):
        result[i] -= matrix[i, i + 1 :] @ result[i + 1 :]
    return result


def _projection(covariance, c, k, total):
    """Preserve cancellations in both the weights and the Schur complement."""
    rhs = _rational(c)
    coefficients = _solve(covariance, rhs)
    variance = total
    if total:
        reference = Fraction(total)
        reduction = rhs @ coefficients
        residual = reference - reduction
        tolerance = Fraction(8 * k.shape[1] * _EPS)
        if reduction < 0 or residual < -tolerance * max(reference, reduction):
            raise ValueError("Expected positive semidefinite joint covariance")
        variance = float(max(0, residual))
        if residual > 0 and not variance:
            raise ValueError("Variance exceeds floating point range")
    return coefficients @ _rational(k), variance


def common_level(
    values,
    contrasts,
    covariance,
    cross_covariance,
    *,
    reference,
    reference_variance=None,
):
    """Estimate a common level by removing correlated noise from a reference.

    Parameters
    ----------
    values : array_like of shape (n,)
        Finite measurements of the same scalar.
    contrasts : array_like of shape (n - 1, n)
        Independent dimensionless rows K summing to zero. Differences
        are K times values, e.g. [-1, 1] means second minus first.
    covariance : array_like of shape (n - 1, n - 1)
        Positive definite covariance S of the differences in squared units.
    cross_covariance : array_like of shape (n - 1,)
        Covariance c of each signed difference with the reference in
        squared units. Use the same basis and sign as K.
    reference : int
        Zero-based index of the reference measurement.
    reference_variance : float, optional
        Total reference variance in squared units. Omit when a shared
        additive offset has unknown variance and is uncorrelated with
        all differences. Its coefficient remains one in the estimate.

    Returns
    -------
    CommonLevel
        Weights, estimate and propagated variance if known.

    Raises
    ------
    TypeError, ValueError
        For incompatible dimensions, invalid values, dependent contrasts,
        singular contrast covariance, indefinite joint covariance or weights
        that overflow, round from nonzero to zero or cannot preserve a
        unit response to a common offset. A nonzero level or positive variance
        that rounds to zero also raises a numerical range error.

    Notes
    -----
    Every unbiased linear estimate can be written as the reference minus
    b times the differences. Minimising its variance gives S b = c and
    reduces the reference variance by cᵀ b. Allow negative roundoff in
    this subtraction up to 8 n float64 epsilons of the larger term.
    Use the same symmetry tolerance and pairwise means as
    `correlated_contrasts` for both validation and solution.
    After checking the scaled covariance, solve and form both the weights
    and variance with exact fractions of the binary64 inputs. Check the
    sum of the rounded weights exactly against one with an absolute
    tolerance of 8 n float64 epsilons. Exact arithmetic avoids
    rounding away a positive residual or introducing a spurious weight
    on a large reading. Rational elimination can be costly for large systems.

    Examples
    --------
    >>> fit = common_level([2, 6], [[-1, 1]], [[4]], [-2],
    ...                    reference=0, reference_variance=1)
    >>> fit.value, fit.variance
    (4.0, 0.0)
    """
    y = _array(values, "values", (1,))
    k = _array(contrasts, "contrasts", (2,))
    c = _array(cross_covariance, "cross covariance", (1,))
    n = y.size
    if k.shape != (n - 1, n) or c.size != n - 1:
        raise ValueError("Expected n - 1 contrasts and cross covariances")
    if (
        not isinstance(reference, (int, np.integer))
        or isinstance(reference, bool)
        or not 0 <= reference < n
    ):
        raise ValueError("Invalid reference index")
    scale = np.max(abs(k), axis=1)
    if np.any(scale == 0):
        raise ValueError("Zero contrast")
    rows = k / scale[:, None]
    if np.any(abs(rows.sum(axis=1)) > n * _EPS * abs(rows).sum(axis=1)):
        raise ValueError("Contrasts must cancel a common offset")
    if np.linalg.matrix_rank(rows) != n - 1:
        raise ValueError("Dependent contrasts")

    covariance = _contrast_covariance(
        _array(covariance, "contrast covariance", (2,)), n - 1
    )
    total = None
    if reference_variance is not None:
        total = float(_array(reference_variance, "reference variance", (0,)))
        if total < 0 or (total == 0 and np.any(c != 0)):
            raise ValueError("Expected positive semidefinite joint covariance")

    projection, variance = _projection(covariance, c, k, total)
    projection[reference] -= 1
    try:
        weights = -projection.astype(float)
    except OverflowError as exc:
        raise ValueError("Level calculation exceeds floating point range") from exc

    if np.any(projection[weights == 0] != 0):
        raise ValueError("Nonzero weight exceeds floating point range")

    # Even a unit sum can overflow in partial sums of opposing weights.
    if abs(sum(map(Fraction, weights)) - 1) > 8 * n * _EPS:
        raise ValueError("Cannot represent weights with unit sum")

    # Accumulate exact binary differences and products so a common mode
    # cancels before multiplication, even for large opposing weights.
    origin = Fraction(y[reference])
    level = origin - sum(
        p * (Fraction(x) - origin) for p, x in zip(projection, y, strict=True)
    )
    try:
        value = float(level)
    except OverflowError as exc:
        raise ValueError("Level calculation exceeds floating point range") from exc

    if level and not value:
        raise ValueError("Level calculation exceeds floating point range")
    return CommonLevel(weights, value, variance)
