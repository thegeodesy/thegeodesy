"""Local propagation through the estimating equations of a fit."""

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np

from ._linear import _EPS, _column_norms, _whiten, adjust_linear


@dataclass(frozen=True, slots=True, eq=False)
class _Sensitivity:
    """Observation gain and local design derivatives of a linear model."""

    gain: np.ndarray
    covariance: np.ndarray
    _curvature_inverse: np.ndarray = field(repr=False)
    _score: np.ndarray = field(repr=False)
    _parameters: np.ndarray = field(repr=False)

    def design_gain(self, column):
        """Differentiate the fit with respect to a design column.

        Parameters
        ----------
        column : int
            Zero-based parameter index j, from 0 to p - 1.

        Returns
        -------
        ndarray of shape (p, n)
            Derivative in parameter units per unit change of A[i, j]
            at fixed observations and covariance, in row order.

        Raises
        ------
        ValueError
            For an invalid column index.

        Notes
        -----
        A design perturbation changes both the residual and the design
        transpose in the score. For fitted coefficient xⱼ the two terms
        are -xⱼ G and the outer product of the jth inverse curvature
        column with the observation score. G is the observation gain.
        """
        if (
            isinstance(column, bool)
            or not isinstance(column, Integral)
            or not 0 <= column < len(self._parameters)
        ):
            raise ValueError("Expected a design column index")
        return (
            np.outer(self._curvature_inverse[:, column], self._score)
            - self._parameters[column] * self.gain
        )


@dataclass(frozen=True, slots=True, eq=False)
class HuberSensitivity(_Sensitivity):
    """Local derivatives with the active Huber groups fixed.

    Attributes
    ----------
    gain : ndarray of shape (p, n)
        Change in each fitted parameter per unit change of an observation.
    covariance : ndarray of shape (p, p)
        First-order propagation of the supplied total covariance through
        the fitted estimator, in products of parameter units. Large
        perturbations can change the active groups. Use refitting to
        investigate sampling behaviour in that case.
    """


def _check_smooth(radii, cutoff, rtol):
    if np.any(abs(radii - cutoff) <= max(64 * _EPS, 4 * rtol) * cutoff):
        raise ValueError("Huber derivative is undefined at the cutoff")


def _score_root(matrix, residual, index, weights):
    """Apply a symmetric square root of the block score derivative."""
    out = matrix.copy()
    for group in np.flatnonzero(weights < 1):
        rows = np.flatnonzero(index == group)
        if len(rows) == 1:
            out[rows] = 0
        else:
            block = residual[rows]
            direction = block / np.hypot.reduce(block)
            out[rows] = np.sqrt(weights[group]) * (
                matrix[rows] - np.outer(direction, direction @ matrix[rows])
            )
    return out


def _sensitivity(fit):
    problem = fit._problem
    _check_smooth(fit.radii, problem.cutoff, problem.rtol)
    n, p = problem.design.shape
    white = _whiten(problem.lower, fit.residuals - problem.shared @ fit.source_offsets)
    system = problem.system()

    def root(matrix):
        return _score_root(matrix, white, problem.index, fit.weights)

    # Retain the source penalty rows and check rank against the original
    # column norms, before projection can cancel a direction.
    tangent = adjust_linear(
        root(system),
        np.zeros(len(system)),
        np.ones(len(system)),
        rcond=max(problem.rcond, 32 * _EPS * max(system.shape)),
        column_scales=_column_norms(system),
    )
    gain_white = root(tangent.gain[:p].T)[:n].T
    gain = _whiten(problem.lower, gain_white.T, transpose=True).T
    response = gain @ problem.shared
    covariance = gain_white @ gain_white.T + response @ response.T
    score = _whiten(problem.lower, white * fit.weights[problem.index], transpose=True)
    return HuberSensitivity(
        gain, covariance, tangent.covariance[:p, :p], score, fit.parameters.copy()
    )
