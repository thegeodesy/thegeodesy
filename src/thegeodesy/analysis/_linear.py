"""Dense least squares in the caller's numerical units."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from ._propagation import _real

_EPS = np.finfo(float).eps


class RankError(ValueError):
    """A design has fewer independent directions than required.

    Attributes
    ----------
    rank, columns : int
        Numerical rank and number of parameter columns, respectively.
    """

    def __init__(self, rank, columns):
        self.rank = rank
        self.columns = columns
        super().__init__(f"Design rank {rank} of {columns}")


@dataclass(frozen=True, slots=True, eq=False)
class LinearAdjustment:
    """Generalised least-squares estimates for n observations and p parameters.

    Attributes
    ----------
    parameters : ndarray of shape (p,)
        Estimated values in parameter units, in design column order.
    gain : ndarray of shape (p, n)
        Signed derivative of the estimates with respect to observations,
        holding the design and weights fixed.
    covariance : ndarray of shape (p, p)
        Formal covariance in products of parameter units, with no
        residual rescaling. Propagate the actual sources through the
        gain separately if the input covariance only defines fit weights.
    residuals, weighted_residuals : ndarray of shape (n,)
        Observed minus fitted values in observation order and the result
        of applying the precision matrix to those residuals.
    chi_square : float
        Squared norm of the whitened residuals, dimensionless.
    rank, degrees_of_freedom : int
        Number of identifiable parameters and residual degrees of freedom.
    """

    parameters: np.ndarray
    gain: np.ndarray
    covariance: np.ndarray
    residuals: np.ndarray
    weighted_residuals: np.ndarray
    chi_square: float
    rank: int
    degrees_of_freedom: int


def _check_values(value):
    if isinstance(value, (list, tuple)):
        for entry in value:
            _check_values(entry)
    else:
        _real(value)


def _array(value, name, ndim):
    _check_values(value)
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise TypeError(f"Expected real numerical {name}")
    array = np.asarray(raw, dtype=float)
    if array.ndim not in ndim or not array.size or not np.isfinite(array).all():
        raise ValueError(f"Check dimensions and finite values of {name}")
    return array


def _inputs(design, observations, covariance, rcond):
    a = _array(design, "design", (2,))
    y = _array(observations, "observations", (1,))
    c = _array(covariance, "covariance", (1, 2))
    n = a.shape[0]
    if y.size != n or c.shape not in ((n,), (n, n)):
        raise ValueError(
            "Design, observations and covariance must share row order and size"
        )
    if rcond is None:
        rcond = _EPS * max(a.shape)
    elif not isinstance(rcond, (float, int, np.floating)) or not 0 < rcond < 1:
        raise ValueError("Expected 0 < rcond < 1")
    return a, y, c, rcond


def _cholesky(c):
    var = c if c.ndim == 1 else c.diagonal()
    if np.any(var <= 0):
        raise ValueError("Expected positive definite observation covariance")
    std = np.sqrt(var)
    if c.ndim == 1:
        return std

    corr = c / std[:, None] / std
    if not np.isfinite(corr).all() or np.max(abs(corr - corr.T)) > 8 * len(c) * _EPS:
        raise ValueError("Expected symmetric observation covariance")
    spectrum = np.linalg.eigvalsh(corr)
    if spectrum[0] <= len(c) * _EPS * spectrum[-1]:
        raise ValueError(
            "Singular covariance. Expected positive definite observation covariance"
        )
    return std[:, None] * np.linalg.cholesky(corr)


def _whiten(lower, values, *, transpose=False):
    if lower.ndim == 1:
        return values / (lower if values.ndim == 1 else lower[:, None])
    return solve_triangular(lower, values, lower=True, trans="T" if transpose else "N")


def _decompose(design, scales, rcond):
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("Expected finite positive column scales")
    left, singular, right = np.linalg.svd(design / scales, full_matrices=False)
    rank = int(np.count_nonzero(singular > rcond * max(1.0, singular[0])))
    if rank < design.shape[1]:
        raise RankError(rank, design.shape[1])
    return left, singular, right


def adjust_linear(design, observations, covariance, *, rcond=None, column_scales=None):
    """Estimate parameters of a linear model with fixed observation covariance.

    Parameters
    ----------
    design : array_like of shape (n, p)
        Full column rank matrix A. Entry (i, j) is in observation i's
        units per unit of parameter j. Supply finite real magnitudes
        throughout, converting physical quantities before calling.
    observations : array_like of shape (n,)
        Measured values y in row order. Subtract any known offsets first.
        Centre large common levels to preserve small residuals.
    covariance : array_like of shape (n, n) or (n,)
        Positive definite observation covariance C in product units, or
        independent variances in squared units. The vector form avoids
        allocating a square observation matrix.
    rcond : float, optional
        Relative rank tolerance between zero and one, default
        max(n, p) times float64 machine epsilon. Retain singular values
        above rcond times the larger of one and the largest singular value
        of the scaled design.
    column_scales : array_like of shape (p,), optional
        Positive divisors for an additional rank check before whitening.
        Use norms of the uncancelled responses when a differenced column
        may contain only roundoff. By default only check the whitened
        design, scaling each column to unit norm.

    Returns
    -------
    LinearAdjustment
        Estimates, sensitivity, covariance and residual diagnostics.

    Raises
    ------
    TypeError, ValueError
        For invalid arrays, units, scales, tolerances or covariance.
    FloatingPointError
        If the solution overflows. Centre the observations or change units.
    RankError
        If either rank check fails.

    Notes
    -----
    For y = A x + e with covariance C = L Lᵀ, minimise the squared
    norm of L⁻¹(y - A x) [1]_. Compute the gain G = (L⁻¹ A)⁺ L⁻¹
    by a column-scaled singular value decomposition and triangular solves.
    The formal parameter covariance is G C Gᵀ. The correlation matrix
    must have smallest eigenvalue above n times machine epsilon times
    its largest eigenvalue.

    References
    ----------
    .. [1] Snow, K. (2026). Adjustment Computations, Ohio State University,
       section 3.8, table 3.9.
       https://earthsciences.osu.edu/sites/default/files/2026-01/Adjustment_Computations_2026-01-05.pdf

    Examples
    --------
    >>> from thegeodesy.analysis import adjust_linear
    >>> fit = adjust_linear([[1], [1]], [1, 5], [[4, 1], [1, 2]])
    >>> fit.parameters.round(6).tolist()
    [4.0]
    >>> fit.gain.round(6).tolist()
    [[0.25, 0.75]]
    """
    a, y, c, rcond = _inputs(design, observations, covariance, rcond)
    n, p = a.shape
    lower = _cholesky(c)
    if column_scales is not None:
        scales = _array(column_scales, "column scales", (1,))
        if scales.shape != (p,):
            raise ValueError("Supply one scale per design column")
        _decompose(a, scales, rcond)

    white = _whiten(lower, a)
    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(white, axis=0)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        norms = np.hypot.reduce(white, axis=0)
    norms[norms == 0] = 1
    left, singular, right = _decompose(white, norms, rcond)
    inverse = ((right.T / singular) @ left.T) / norms[:, None]
    gain = _whiten(lower, inverse.T, transpose=True).T
    with np.errstate(over="raise", invalid="raise"):
        parameters = gain @ y
        residuals = y - a @ parameters
    scaled = _whiten(lower, residuals)
    weighted = _whiten(lower, scaled, transpose=True)
    with np.errstate(over="raise", invalid="raise"):
        covariance = inverse @ inverse.T
        cost = float(scaled @ scaled)
    if (
        not np.isfinite(weighted).all()
        or not np.isfinite(cost)
        or not np.isfinite(covariance).all()
    ):
        raise FloatingPointError("Nonfinite adjustment result")
    return LinearAdjustment(
        parameters,
        gain,
        covariance,
        residuals,
        weighted,
        cost,
        p,
        n - p,
    )
