"""Nonlinear condition equations with measured arguments."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.linalg import solve_triangular

from ._constraints import _modes
from ._linear import _array, _cholesky, adjust_linear


class ConvergenceError(RuntimeError):
    """The adjustment exhausted its iteration limit without convergence.

    Attributes
    ----------
    iterations : int
        Number of attempted updates.
    """

    def __init__(self, iterations, method="Gauss-Helmert"):
        self.iterations = iterations
        super().__init__(
            f"{method} adjustment did not converge in {iterations} iterations"
        )


@dataclass(frozen=True, slots=True, eq=False)
class ImplicitAdjustment:
    """Local Gauss-Helmert solution for p parameters and n observations.

    Attributes
    ----------
    parameters, adjusted_observations : ndarray
        Estimates of shapes (p,) and (n,) in their original units.
    residuals : ndarray of shape (n,)
        Observed minus adjusted values. Subtract these from the input
        observations to obtain the adjusted observations.
    gain, observation_gain : ndarray
        Tangent sensitivities of the parameters and adjusted observations
        to the original observations, shapes (p, n) and (n, n) respectively.
        Each entry is in output units per input unit.
    joint_covariance : ndarray of shape (p + n, p + n)
        First-order covariance of parameters followed by adjusted
        observations in product units, with the input variance scale.
    chi_square : float
        Squared norm of the standardised observation corrections.
    degrees_of_freedom, iterations : int
        Number of conditions minus p and number of linearisations.
    closure : ndarray
        Signed condition values at the reported solution, in equation units.
    """

    parameters: np.ndarray
    adjusted_observations: np.ndarray
    residuals: np.ndarray
    gain: np.ndarray
    observation_gain: np.ndarray
    joint_covariance: np.ndarray
    chi_square: float
    degrees_of_freedom: int
    iterations: int
    closure: np.ndarray

    @property
    def covariance(self):
        """Formal parameter covariance in design order and product units."""
        p = self.parameters.size
        return self.joint_covariance[:p, :p]


def _evaluate(model, parameters, adjusted, count):
    f, a, b = model(parameters.copy(), adjusted.copy())
    f = _array(f, "condition values", (1,))
    a = _array(a, "parameter Jacobian", (2,))
    b = _array(b, "observation Jacobian", (2,))
    if (
        (count is not None and count != f.size)
        or a.shape != (f.size, parameters.size)
        or b.shape != (f.size, adjusted.size)
    ):
        raise ValueError("Inconsistent dimensions of conditions and Jacobians")
    return f, a, b


def adjust_implicit(
    model,
    initial,
    observations,
    covariance,
    *,
    max_iterations=30,
    rtol=1e-11,
    atol=1e-10,
):
    """Fit implicit conditions by adjusting parameters and measured arguments together.

    Parameters
    ----------
    model : callable
        Given parameter and adjusted observation vectors (x, l), return
        the condition vector f(x, l) of shape (m,) and its two Jacobians
        A = ∂f/∂x and B = ∂f/∂l of shapes (m, p) and (m, n), in that
        order. Conditions equal zero at a solution. Keep the equation
        order and units fixed. A must have full column rank and B C Bᵀ
        must be positive definite at each iteration.
    initial : array_like of shape (p,)
        Starting parameter values near the desired solution.
    observations : array_like of shape (n,)
        Original measured values y. Use finite real magnitudes throughout.
        Centre large common levels before fitting. Each Jacobian entry
        uses the equation unit per unit of its input.
    covariance : array_like of shape (n, n) or (n,)
        Fixed positive semidefinite covariance C in products of observation
        units or independent variances in squared units. Exact arguments
        have zero variance. Include each measured argument only once.
    max_iterations : int, default 30
        Positive upper bound on linearisations, including the final check.
    rtol : float, default 1e-11
        Nonnegative relative tolerance on parameter and correction changes.
    atol : float, default 1e-10
        Positive absolute tolerance in each parameter's units and in
        standard deviations for observation updates and equation closure.

    Returns
    -------
    ImplicitAdjustment
        Converged estimates, corrections, tangent gains and joint uncertainty.

    Raises
    ------
    TypeError, ValueError
        For invalid arrays, settings or Jacobians, deficient parameter
        rank or singular condition covariance.
    FloatingPointError
        If sensitivities or covariance exceed the numerical range.
    ConvergenceError
        If the iteration limit is reached before both the updates and
        equation closure are small enough.

    Notes
    -----
    Let v = l - y. At each linearisation minimise the squared standardised
    total correction v_new subject to A dx + B v_new = B v - f [1]_.
    The linear fit of B v - f with covariance S = B C Bᵀ gives gain G
    and residual r. Update v_new = C Bᵀ S⁻¹ r relative to the original y.
    The tangent gains are -G B and I - C Bᵀ S⁻¹ (I - A G) B.
    This local first-order approximation omits curvature terms in the
    sensitivity. Convergence does not establish a global minimum.

    References
    ----------
    .. [1] Snow, K. (2026). Adjustment Computations, Ohio State University,
       section 8.9, Gauss-Helmert model.
       https://earthsciences.osu.edu/sites/default/files/2026-01/Adjustment_Computations_2026-01-05.pdf

    Examples
    --------
    Two observations of the same level, in metres.

    >>> import numpy as np
    >>> from thegeodesy.analysis import adjust_implicit
    >>> def level(x, measured):
    ...     return x[0] - measured, np.ones((2, 1)), -np.eye(2)
    >>> result = adjust_implicit(level, [0], [2, 4], [1, 1])
    >>> result.adjusted_observations.round(6).tolist()
    [3.0, 3.0]
    """
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, Integral)
        or max_iterations < 1
    ):
        raise ValueError("Expected a positive integer max_iterations")
    if (
        any(
            not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol)
            for tol in (atol, rtol)
        )
        or atol <= 0
        or not 0 <= rtol < 1
    ):
        raise ValueError("Expected finite atol > 0 and 0 <= rtol < 1")

    x = _array(initial, "initial parameters", (1,)).copy()
    y = _array(observations, "observations", (1,))
    c = _array(covariance, "observation covariance", (1, 2))
    if c.shape not in ((y.size,), (y.size, y.size)):
        raise ValueError("Observation covariance has the wrong shape")
    # Factor once in correlation units, including any common sources and
    # fixed arguments. Use the same factor throughout the linearisation.
    std, modes, _ = _modes(c, True)
    effect = std[:, None] * modes
    variances = c if c.ndim == 1 else c.diagonal()
    effect[variances == 0] = 0
    correction = np.zeros_like(y)
    count = None
    for iteration in range(1, max_iterations + 1):
        adjusted = y + correction
        f, a, b = _evaluate(model, x, adjusted, count)
        count = f.size
        projected = b @ effect
        # Cancellation of a common source can leave eigenvector noise.
        # Scaling such a row by its own tiny deviation would turn a
        # deterministic equation into a spurious full-rank observation.
        envelope = abs(b) @ abs(effect)
        threshold = 8 * np.finfo(float).eps * y.size * np.linalg.norm(envelope, axis=1)
        if np.any(np.linalg.norm(projected, axis=1) <= threshold):
            raise ValueError("Expected positive definite condition covariance")
        s = projected @ projected.T
        fit = adjust_linear(a, b @ correction - f, s)
        candidate = effect @ (projected.T @ fit.weighted_residuals)

        if (
            np.all(abs(fit.parameters) <= atol + rtol * abs(x))
            and np.all(
                abs(candidate - correction) <= atol * std + rtol * abs(correction)
            )
            and np.all(abs(f) <= atol * np.sqrt(s.diagonal()))
        ):
            iterations = iteration
            break
        x += fit.parameters
        correction = candidate
    else:
        raise ConvergenceError(max_iterations)

    gain = -fit.gain @ b
    # Apply the two inverse square roots separately. Forming S⁻¹B can
    # overflow even when both gains are representable.
    root = _cholesky(s)
    weighted_sources = solve_triangular(root, projected, lower=True)
    weighted_derivative = solve_triangular(root, b + a @ gain, lower=True)
    observation_gain = np.eye(y.size) - effect @ (
        weighted_sources.T @ weighted_derivative
    )
    response = np.vstack((gain, observation_gain)) @ effect
    joint = response @ response.T
    if not all(np.isfinite(v).all() for v in (gain, observation_gain, joint)):
        raise FloatingPointError("Nonfinite adjustment gain or joint covariance")
    return ImplicitAdjustment(
        x,
        adjusted,
        -correction,
        gain,
        observation_gain,
        joint,
        fit.chi_square,
        fit.degrees_of_freedom,
        iterations,
        f,
    )
