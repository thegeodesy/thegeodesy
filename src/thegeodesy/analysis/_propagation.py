"""First-order covariance propagation in independent source coordinates.

Adapted from gMeterPy's signed uncertainty calculation under the MIT license.
See JCGM 102:2011, section 6, for propagation with multiple output quantities.
"""

import numpy as np
from scipy import sparse


class _ResponseOverflow(ValueError):
    """A finite response became nonfinite during sparse propagation."""


def _real(value):
    if hasattr(value, "units") or hasattr(value, "unit") or np.iscomplexobj(value):
        raise TypeError("Expected real numerical magnitudes without units")
    if np.any(getattr(value, "mask", False)):
        raise ValueError("Expected unmasked responses")


def covariance_factor(covariance):
    """Factor a positive semidefinite covariance into signed source responses.

    Parameters
    ----------
    covariance : array_like of shape (n, n)
        Finite real covariance in the product units of the corresponding
        variables, in their original order. The matrix must be nonempty.

    Returns
    -------
    scipy.sparse.csr_matrix
        Matrix B with n rows and n columns satisfying B Bᵀ = covariance
        to roundoff. Retain the same B when reusing a correlated input.
        Eigenvector signs and the basis in degenerate subspaces can vary
        across factorizations.

    Raises
    ------
    TypeError, ValueError
        For invalid, asymmetric or indefinite covariance.

    Notes
    -----
    Allow eight times n times float64 machine epsilon times the largest
    absolute entry for symmetry and eigensolver roundoff at zero. Reject
    negative variances and clamp only tolerated negative eigenvalues.
    An exactly constant covariance uses one common direction in the
    last column. Other matrices use a dense eigensolve. When a symmetric
    matrix has identical rows, factor the distinct observations after
    validating the full matrix, then repeat their signed responses.
    No tolerance is used to identify repeats.
    """
    _real(covariance)
    covariance = np.asarray(covariance, dtype=float)
    if (
        covariance.ndim != 2
        or not covariance.size
        or covariance.shape[0] != covariance.shape[1]
        or not np.isfinite(covariance).all()
    ):
        raise ValueError("Expected a finite nonempty square covariance")

    # An eigensolve can turn an exact common source into spurious
    # independent contrasts. Preserve the full response width.
    variance = covariance[0, 0]
    if variance > 0 and np.all(covariance == variance):
        size = len(covariance)
        rows = np.arange(size)
        return sparse.csr_matrix(
            (np.full(size, np.sqrt(variance)), (rows, np.full(size, size - 1))),
            shape=covariance.shape,
        )

    _, values, vectors = _covariance_eigh(covariance)

    # An exact repeat has zero difference variance. Even a small
    # perturbation of its response can masquerade as new information.
    if np.array_equal(covariance, covariance.T):
        size = len(covariance)
        _, first, group = np.unique(
            covariance, axis=0, return_index=True, return_inverse=True
        )
        if len(first) < size:
            distinct = covariance_factor(covariance[np.ix_(first, first)])
            expanded = distinct[group.reshape(-1)]
            padding = sparse.csr_matrix((size, size - len(first)))
            return sparse.hstack((padding, expanded), format="csr")

    return sparse.csr_matrix(vectors * np.sqrt(np.maximum(0, values)))


def _covariance_eigh(covariance):
    """Check a finite square matrix and return its symmetric part and eigenpairs."""
    size = len(covariance)
    scale = np.max(np.abs(covariance))
    tol = size * np.finfo(float).eps * scale * 8
    if (
        np.any(np.diag(covariance) < 0)
        or np.max(np.abs(covariance - covariance.T)) > tol
    ):
        raise ValueError("Expected a symmetric covariance with nonnegative variances")

    symmetric = (covariance + covariance.T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    if not np.isfinite(values).all() or values.min() < -tol:
        raise ValueError("Covariance must be positive semidefinite")
    return symmetric, values, vectors


def response_matrix(value, rows, columns=None):
    """Validate shape, sparse storage and finite entries on a detached copy."""
    _real(value)
    if np.ndim(value) != 2:
        raise ValueError("Expected a two-dimensional response matrix")
    matrix = sparse.csr_matrix(value, dtype=float, copy=True)
    matrix.check_format(full_check=True)
    if (
        matrix.shape[0] != rows
        or not matrix.shape[1]
        or (columns is not None and matrix.shape[1] != columns)
        or not np.isfinite(matrix.data).all()
    ):
        raise ValueError("Invalid dimensions or nonfinite response matrix")
    if (
        not matrix.has_canonical_format
        and not matrix.sorted_indices().has_canonical_format
    ):
        matrix.sum_duplicates()
        if not np.isfinite(matrix.data).all():
            raise ValueError("Nonfinite summed response")
    return matrix


def _size(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Expected a positive integer size")
    return int(n)


def propagate_responses(size, *paths):
    """Combine all signed paths from each source through numerical Jacobians.

    Parameters
    ----------
    size : int
        Positive number of output components.
    *paths : pairs of matrix and mapping
        For an input of length n, give its (size, n) Jacobian and a mapping
        of source keys to (n, k) response matrices. Each key identifies a
        fixed ordered basis of k independent directions. Supply consistent
        units per row and per column as real dense or sparse matrices.

    Returns
    -------
    dict
        One CSR response matrix of shape (size, k) per source in order of
        first appearance. Zero responses retain their source identity.

    Raises
    ------
    TypeError, ValueError
        If dimensions, coefficients or source widths are invalid.

    Examples
    --------
    A common offset cancels in a difference even though each reading is
    uncertain. The independent noise contributions retain their signs.

    >>> from thegeodesy.analysis import propagate_responses
    >>> inputs = {"zero": [[1], [1]], "noise": [[3, 0], [0, 4]]}
    >>> change = propagate_responses(1, ([[-1, 1]], inputs))
    >>> int(change["zero"].count_nonzero())
    0
    >>> change["noise"].toarray().tolist()
    [[-3.0, 4.0]]
    """
    size = _size(size)
    result = {}
    for jacobian, effects in paths:
        derivative = response_matrix(jacobian, size)
        for key, matrix in effects.items():
            prior = result.get(key)
            width = None if prior is None else prior.shape[1]
            response = derivative @ response_matrix(matrix, derivative.shape[1], width)
            if prior is not None:
                response = prior + response
            if not np.isfinite(response.data).all():
                raise _ResponseOverflow("Nonfinite propagated response")
            result[key] = response.tocsr()
    return result


def cross_covariance(left, right, *, shape):
    """Compute the cross-covariance between two sets of evaluated responses.

    Parameters
    ----------
    left, right : mappings
        Signed responses to independent, unit-standard-deviation directions.
        Keys shared across mappings must refer to identical ordered source
        bases. Matrix row counts are the respective numbers of outputs.
        Only evaluated sources may be supplied.
    shape : pair of int
        Positive row counts (m, n), including for empty mappings.

    Returns
    -------
    numpy.ndarray of shape (m, n)
        Dense sum of left times right transpose for each shared source.
        Elements use the product of the corresponding output units.

    Raises
    ------
    TypeError, ValueError
        If a matrix, dimension or shared basis width is invalid.

    Examples
    --------
    >>> from thegeodesy.analysis import cross_covariance
    >>> cross_covariance({"a": [[2]]}, {"a": [[-3]]}, shape=(1, 1)).item()
    -6.0
    """
    m, n = map(_size, shape)
    result = np.zeros((m, n))
    for key, matrix in left.items():
        first = response_matrix(matrix, m)
        if key in right:
            second = response_matrix(right[key], n, first.shape[1])
            result += (first @ second.T).toarray()
    for key, matrix in right.items():
        if key not in left:
            response_matrix(matrix, n)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite covariance")
    return result
