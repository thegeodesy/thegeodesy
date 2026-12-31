"""Least squares for prescribed complex waves and wave groups."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._blocked_qr import checked_float, reduce_system


@dataclass(frozen=True, slots=True, eq=False)
class ConstituentFit:
    """Minimum-norm representative in the supplied numerical units.

    Attributes
    ----------
    coefficients : complex ndarray of shape (m,)
        Wave coefficients in input order. A wave is individually estimable
        only if both its parameter rows vanish in the null space to roundoff.
    nuisance : ndarray of shape (k,)
        Real nuisance estimates. Each parameter has observation units divided
        by the units of its column.
    rank : int
        Retained rank of the complete weighted design.
    null_space : ndarray of shape (p, p - rank)
        Orthonormal unresolved directions, with p = k + 2m. Rows follow
        nuisance, all real parts, then all imaginary parts.
    covariance : ndarray of shape (p, p)
        Formal covariance of the representative in the same order, in
        products of parameter units. Zero variance along discarded directions
        reflects truncation and gives no evidence of precision there.
    degrees_of_freedom : int
        Number of positive weights less rank.
    """

    coefficients: np.ndarray
    nuisance: np.ndarray
    rank: int
    null_space: np.ndarray
    covariance: np.ndarray
    degrees_of_freedom: int


def _validate_input(value):
    if hasattr(value, "units") or hasattr(value, "unit"):
        raise TypeError("Supply numerical magnitudes without units")
    if np.ma.isMaskedArray(value):
        raise ValueError("Supply unmasked arrays")
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        for item in value.flat:
            _validate_input(item)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _validate_input(item)


def _array(value, ndim, kinds="iuf"):
    _validate_input(value)
    array = np.asarray(value)
    if array.dtype.kind not in kinds:
        raise TypeError("Unexpected numerical type")
    if array.ndim != ndim:
        raise ValueError(f"Expected {ndim} dimensions")
    return array


def fit_constituents(
    y, z, *, nuisance=None, weights=None, block_size=8192, atol=0.0, rtol=None
):
    """Fit y = X b + Re(z c) with independent observation errors.

    Parameters
    ----------
    y : array_like of shape (n,)
        Finite real observations in one numerical unit.
    z : array_like of shape (n, m)
        Finite complex wave or group columns, m >= 1. Supply phases,
        amplitudes, time origin and frame consistently across rows.
        For exp(i phase) a positive sine has coefficient -1j.
    nuisance : array_like of shape (n, k), optional
        Finite real design X. No intercept or trend is added implicitly.
    weights : array_like of shape (n,), optional
        Finite non-negative inverse variances in inverse squared observation
        units, default ones. Zero excludes a finite row. At least one weight
        must be positive. Positive weights must remain finite and positive
        in double precision. Covariance uses no residual rescaling.
    block_size : int, optional
        Positive number of observations per QR step, default 8192.
    atol, rtol : float, optional
        Finite non-negative cutoffs. Keep singular values strictly above
        max(atol, rtol * largest) in the weighted design. The absolute
        default is zero. The relative default is double precision epsilon
        times the larger of active row count and parameter count.

    Returns
    -------
    ConstituentFit
        Inspect the null space before interpreting individual estimates.

    Raises
    ------
    TypeError
        For units, unsupported numerical types or non-integral block size.
    ValueError
        For invalid shapes, masks, values or ranges, including a non-finite
        factorisation or results outside double precision range.

    Notes
    -----
    Two passes use one power of two for the whole weighted design and
    another for the observations. This preserves the minimum-norm metric.
    QR preserves the residual norm of the augmented real system. Inverting
    only retained singular directions gives a gain G on whitened data and
    covariance G Gᵀ. Array inputs need O(block_size p + p²) extra storage.

    Examples
    --------
    >>> fit = fit_constituents([0, 1, 0, -1], [[1], [1j], [-1], [-1j]])
    >>> np.allclose(fit.coefficients, [-1j])
    True
    """
    y = _array(y, 1)
    z = _array(z, 2, "iufc")
    x = None if nuisance is None else _array(nuisance, 2)
    if weights is not None:
        weights = _array(weights, 1)
    if not z.shape[1] or any(
        len(a) != len(y) for a in (z, x, weights) if a is not None
    ):
        raise ValueError("Expected matching rows and at least one wave")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)):
        raise TypeError("Expected integer block size")
    if block_size < 1:
        raise ValueError("Expected positive block size")
    for cutoff in (atol, rtol if rtol is not None else 0):
        value = _array(cutoff, 0)
        if value < 0 or not np.isfinite(float(value)):
            raise ValueError("Expected finite non-negative cutoff")

        # A positive cutoff must not disappear on conversion to double.
        checked_float(value)

    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            return _fit(y, z, x, weights, int(block_size), atol, rtol)
    except FloatingPointError as error:
        raise ValueError("Fit exceeds floating-point range") from error


def _fit(y, z, x, weights, block_size, atol, rtol):
    factor, count, design_exp, response_exp = reduce_system(
        y, z, x, weights, block_size
    )
    design = factor[:, :-1]
    p = design.shape[1]
    if rtol is None:
        rtol = max(count, p) * np.finfo(float).eps
    left, singular, right = np.linalg.svd(design, full_matrices=True)
    if not all(np.isfinite(a).all() for a in (left, singular, right)):
        raise ValueError("SVD exceeds floating-point range")

    # Compare in original weighted units and restore the gain before squaring.
    spectrum = np.ldexp(singular.astype(np.longdouble), design_exp)
    cutoff = np.longdouble(rtol) * spectrum[0]
    if not np.isfinite(spectrum).all() or not np.isfinite(cutoff):
        raise ValueError("Spectrum exceeds floating-point range")
    rank = int(np.count_nonzero(spectrum > max(np.longdouble(atol), cutoff)))
    gain = right[:rank].T / spectrum[:rank]
    response = np.ldexp(factor[:, -1].astype(np.longdouble), response_exp)
    parameters = checked_float(gain @ (left[:, :rank].T @ response))
    covariance = checked_float(gain @ gain.T)
    m = z.shape[1]
    coefficients = parameters[-2 * m : -m] + 1j * parameters[-m:]
    return ConstituentFit(
        coefficients,
        parameters[: -2 * m],
        rank,
        right[rank:].T,
        covariance,
        count - rank,
    )
