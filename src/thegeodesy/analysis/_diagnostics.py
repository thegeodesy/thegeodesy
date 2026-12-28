"""Fault signatures in a linear model with known observation covariance."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from ._linear import _EPS, _array, _cholesky, _whiten, adjust_linear


@dataclass(frozen=True, slots=True, eq=False)
class FaultDiagnostics:
    """Gaussian reference tests for m specified additive faults and t targets.

    Attributes
    ----------
    leverage : ndarray of shape (n,)
        Diagonal of the fitted-value map in observation order. With
        correlated errors entries need not lie between zero and one.
    observable : ndarray of shape (m,)
        Whether a shift leaves a numerically distinguishable residual.
    amplitude, standard_error, score : ndarray of shape (m,)
        Estimated signed shift and standard uncertainty in each pattern's
        amplitude unit, and their dimensionless ratio. All three are NaN
        for an invisible shift.
    influence : ndarray of shape (t, m)
        Signed target change per unit injected shift, including shifts
        that are invisible to the residual test.
    detectable : ndarray of shape (m,)
        Absolute shift giving the requested detection probability in
        the two-sided test. Infinite for invisible shifts.
    critical : float
        Two-sided normal cutoff with a Bonferroni correction for m tests.
    flagged : ndarray of shape (m,)
        Observable candidates exceeding the cutoff. A flag alone cannot
        identify a cause or justify deletion.
    global_pvalue : float
        Upper tail probability of the quadratic fit statistic under the
        specified null model. NaN if there is no residual redundancy.
    """

    leverage: np.ndarray
    observable: np.ndarray
    amplitude: np.ndarray
    standard_error: np.ndarray
    score: np.ndarray
    influence: np.ndarray
    detectable: np.ndarray
    critical: float
    flagged: np.ndarray
    global_pvalue: float


@np.errstate(over="raise", invalid="raise")
def diagnose_linear(
    design,
    observations,
    covariance,
    patterns=None,
    *,
    targets=None,
    alpha=0.05,
    power=0.8,
):
    """Test specified observation shifts and measure their effect on linear targets.

    Parameters
    ----------
    design, observations, covariance : array_like
        Full rank design A of shape (n, p), values y of shape (n,) and
        known positive definite covariance C of shape (n, n) or variance
        vector of length n. Use the units of ``adjust_linear``.
    patterns : array_like of shape (n, m), optional
        Columns of signed observation changes per unit fault amplitude.
        Default to one unit shift per original observation.
    targets : array_like of shape (t, p), optional
        Linear functionals of the fitted parameters. Default to the
        parameters themselves.
    alpha, power : float, optional
        Upper bound on family false-alarm probability and desired
        detection probability for a single true shift. Require
        0 < alpha < power < 1. Defaults are 0.05 and 0.8.

    Returns
    -------
    FaultDiagnostics
        Reference tests in input order and signed target sensitivities.

    Raises
    ------
    TypeError, ValueError
        If inputs, dimensions, covariance, rank or probabilities are invalid.
    FloatingPointError
        If the diagnostics overflow in the supplied units.

    Notes
    -----
    Use the unmodified least-squares fit under the Gaussian null with
    known scales. With gain G, residual operator R = I - AG and C = LLᵀ,
    a pattern b has residual response q = L⁻¹Rb. Regress L⁻¹Ry on q.
    The score is qᵀL⁻¹Ry / ‖q‖ and the standard error is 1 / ‖q‖ [1]_.
    The target response is TGb. Invert the two normal tails for power.
    These tests assess one specified alternative at a time. Collinear
    residual responses cannot distinguish competing explanations.
    Declare the family before inspecting the data.

    References
    ----------
    .. [1] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, §2, equations 4-5.
       https://doi.org/10.1088/1361-6501/ad28ec

    Examples
    --------
    An error common to all heights moves the mean without leaving a residual.

    >>> from thegeodesy.analysis import diagnose_linear
    >>> result = diagnose_linear([[1]]*3, [2, 3, 4], [1]*3, [[1]]*3)
    >>> result.observable.tolist(), result.influence.round(6).tolist()
    ([False], [[1.0]])
    """
    if (
        not all(isinstance(v, Real) for v in (alpha, power))
        or not 0 < alpha < power < 1
    ):
        raise ValueError("Require 0 < alpha < power < 1")
    if covariance is None:
        raise ValueError("Supply a known observation covariance")
    fit = adjust_linear(design, observations, covariance)
    a = np.asarray(design, dtype=float)
    n, p = a.shape
    b = np.eye(n) if patterns is None else _array(patterns, "patterns", (2,))
    t = np.eye(p) if targets is None else _array(targets, "targets", (2,))
    if b.shape[0] != n or t.shape[1] != p:
        raise ValueError("Check pattern rows and target columns")

    lower = _cholesky(np.asarray(covariance, dtype=float))
    white = _whiten(lower, b)
    white_a = _whiten(lower, a)
    response = fit.gain @ b
    basis, _ = np.linalg.qr(white_a, mode="reduced")
    q = white - basis @ (basis.T @ white)
    norm = np.hypot.reduce(q, axis=0)
    # Account for cancellation between design columns in the projection.
    scale = np.hypot.reduce(abs(white) + abs(white_a) @ abs(response), axis=0)
    visible = norm > 32 * _EPS * max(n, p) * scale
    se = np.full(b.shape[1], np.nan)
    se[visible] = 1 / norm[visible]
    score = np.full_like(se, np.nan)
    score[visible] = (q[:, visible] * se[visible]).T @ _whiten(lower, fit.residuals)

    critical = float(-ndtri(alpha / (2 * b.shape[1])))
    if not np.isfinite(critical):
        raise ValueError("Probability too small for this test family")

    def difference(shift):
        return ndtr(-critical - shift) + ndtr(shift - critical) - power

    threshold = brentq(difference, 0, critical + 10)
    detectable = np.where(visible, threshold * se, np.inf)
    df = fit.degrees_of_freedom
    return FaultDiagnostics(
        np.einsum("ij,ji->i", a, fit.gain),
        visible,
        score * se,
        se,
        score,
        t @ response,
        detectable,
        critical,
        visible & (abs(score) > critical),
        float(chi2.sf(fit.chi_square, df)) if df else np.nan,
    )
