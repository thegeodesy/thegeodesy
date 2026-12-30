"""Eliminate the design before fitting independent covariance modes."""

import numpy as np
from scipy.linalg import solve_triangular

from ._linear import (
    _EPS,
    LinearAdjustment,
    RankError,
    _array,
    _column_norms,
    _correlation,
    _sensitivity_status,
)


def _modes(covariance, allow_singular):
    """Split off deterministic observations without inverting zero variances."""
    c = covariance if covariance.ndim == 2 else np.diag(covariance)
    var = c.diagonal()
    if np.any(var < 0) or np.any(c[var == 0] != 0) or np.any(c[:, var == 0] != 0):
        raise ValueError("Expected positive semidefinite covariance")
    std = np.where(var == 0, 1, np.sqrt(var))
    values, vectors = np.linalg.eigh(_correlation(c, std))
    tol = len(c) * _EPS * values[-1]
    if values[0] < -8 * tol:
        raise ValueError("Expected positive semidefinite covariance")
    active = values > tol
    if not allow_singular and not active.all():
        raise ValueError("Expected positive definite observation covariance")
    roots = np.sqrt(values[active])
    modes = vectors[:, active]
    return std, modes * roots, (modes / roots) / std[:, None]


def _design_spaces(matrix, rcond):
    """Find identifiable parameters and eliminate them from the equations."""
    n = matrix.shape[1]
    scales = _column_norms(matrix)
    left, singular, right = np.linalg.svd(matrix / scales, full_matrices=True)
    rank = int(np.count_nonzero(singular > rcond * max(1.0, singular[0])))
    equations = left[:, rank:].T
    if rank == n:
        inverse = ((right.T / singular) @ left[:, :n].T) / scales[:, None]
        return inverse, np.empty((n, 0)), equations

    # Compute minimum norm in the original units. Subtracting a large
    # null-space component after back-substitution can erase the estimate.
    basis, upper = np.linalg.qr(scales[:, None] * right[:rank].T, mode="complete")
    reduced = solve_triangular(
        upper[:rank].T, left[:, :rank].T / singular[:rank, None], lower=True
    )
    return basis[:, :rank] @ reduced, basis[:, rank:], equations


def _source_gain(equations, effects, rcond):
    # A closure may already be exact in the original data. A relative
    # threshold based only on the projected effects amplifies roundoff
    # into a fictitious stochastic direction in that case.
    left, singular, right = np.linalg.svd(equations @ effects, full_matrices=False)
    threshold = max(rcond, np.sqrt(len(effects) * _EPS)) * np.linalg.norm(effects)
    keep = singular > threshold
    inverse = (right[keep].T / singular[keep]) @ left[:, keep].T
    return inverse @ equations, int(np.count_nonzero(keep))


def constrained(a, y, c, constraints, allow_singular, allow_rank_deficient, rcond):
    """Solve M x + E z = b with minimum squared source error zᵀz."""
    n, p = a.shape
    std, effects, precision = _modes(c, allow_singular)
    # Give exact rows the same parameter scales as the stochastic
    # design. Otherwise changing µGal to SI units can make a fixed datum
    # appear negligible beside a precisely measured level.
    variances = c if c.ndim == 1 else c.diagonal()
    noisy = variances > 0
    scales = _column_norms(a[noisy] / std[noisy, None])
    std[~noisy] = _column_norms((a[~noisy] / scales).T)
    matrix = a / std[:, None]
    rhs = y / std
    tol = 32 * _EPS * max(a.shape)
    if constraints is not None:
        h = _array(constraints[0], "constraint matrix", (2,))
        d = _array(constraints[1], "constraint values", (1,))
        if h.shape != (len(d), p):
            raise ValueError(
                "Expected one target per constraint and one column per parameter"
            )
        scales = _column_norms((h / scales).T)
        matrix = np.vstack((matrix, h / scales[:, None]))
        rhs = np.concatenate((rhs, d / scales))
        effects = np.pad(effects, ((0, len(d)), (0, 0)))
        # Check the datum alone before unrelated, large observations can
        # affect the rounding allowance for dependent constraints.
        datum = matrix[n:]
        target = rhs[n:]
        solution = np.linalg.lstsq(datum, target, rcond=rcond)[0]
        if np.max(abs(datum @ solution - target)) > tol * np.max(abs(target)):
            raise ValueError("Inconsistent parameter constraints")

    inverse, null, equations = _design_spaces(matrix, rcond)
    rank = p - null.shape[1]
    if rank < p and not allow_rank_deficient:
        raise RankError(rank, p)

    source_gain, dof = _source_gain(equations, effects, rcond)
    z = source_gain @ rhs
    corrected = rhs - effects @ z
    parameters = inverse @ corrected
    # Test the original equation closure against dot-product and
    # orthogonal-decomposition error in the scaled system.
    bound = tol * (
        np.max(abs(rhs))
        + np.max(abs(effects) @ abs(z))
        + np.max(abs(matrix) @ abs(parameters))
    )
    if np.max(abs(corrected - matrix @ parameters)) > bound:
        raise ValueError(
            "Inconsistent exact observation relation or parameter constraints"
        )

    gain = (inverse[:, :n] - (inverse @ effects) @ source_gain[:, :n]) / std
    response = (gain * std) @ effects[:n]
    # Permissive solver options can still yield ordinary full-rank GLS.
    # Check both the input modes and the retained stochastic closures.
    weighted = precision @ z
    status = "unsupported"
    if constraints is None and effects.shape[1] == n and rank == p and dof == n - p:
        status = _sensitivity_status(z, weighted)
    return LinearAdjustment(
        parameters,
        gain,
        response @ response.T,
        y - a @ parameters,
        weighted,
        float(z @ z),
        rank,
        dof,
        null,
        _sensitivity_status=status,
    )
