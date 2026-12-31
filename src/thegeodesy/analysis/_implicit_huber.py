"""Grouped Huber loss on observation corrections in implicit models."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from ._constraints import _modes
from ._huber import _loss, _noise, _partition, _settings
from ._implicit import ConvergenceError, _evaluate
from ._linear import _EPS, _array, _column_norms, adjust_linear
from ._sensitivity import _check_smooth, _score_root
from ._shared import _DEFAULT, labelled_inputs


@dataclass(frozen=True, slots=True, eq=False)
class HuberImplicitAdjustment:
    """Local robust Gauss-Helmert solution with measured arguments.

    Attributes
    ----------
    parameters, adjusted_observations : ndarray
        Estimates of shapes (p,) and (n,) in their original units.
    residuals : ndarray of shape (n,)
        Observed minus adjusted values, including any shared effects.
    source_offsets : ndarray of shape (k,)
        Gaussian source estimates in standard deviation units.
    groups : tuple
        Group labels in order of first appearance.
    radii, weights : ndarray
        Norms of independent standardised corrections and precision
        multipliers in group order. An exact group has radius zero.
    objective : float
        Dimensionless Huber loss plus the Gaussian source penalty.
    gain, observation_gain : ndarray
        Local sensitivities of parameters and adjusted observations to
        measured values, of shapes (p, n) and (n, n) in output per input
        units. These include changes in weights and model Jacobians.
    joint_covariance : ndarray
        First-order covariance of parameters followed by adjusted values
        in product units, of shape (p + n, p + n).
    degrees_of_freedom : int
        Number of conditions less p. Describes geometry only.
    iterations : int
        Number of linearisations, including the final convergence check.
    closure : ndarray
        Signed condition values at the solution, in equation units.
    """

    parameters: np.ndarray
    adjusted_observations: np.ndarray
    residuals: np.ndarray
    source_offsets: np.ndarray
    groups: tuple
    radii: np.ndarray
    weights: np.ndarray
    objective: float
    gain: np.ndarray
    observation_gain: np.ndarray
    joint_covariance: np.ndarray
    degrees_of_freedom: int
    iterations: int
    closure: np.ndarray

    @property
    def covariance(self):
        """Local parameter covariance in design order and product units."""
        p = self.parameters.size
        return self.joint_covariance[:p, :p]


def _group_modes(covariance, shared, index):
    """Represent the total correction as Lz, with independent unit modes."""
    with np.errstate(over="raise", invalid="raise"):
        noise, effects = _noise(covariance, shared, index, allow_singular=True)
    n = len(index)
    factor = np.zeros((n, n))
    labels = []
    for i in range(index.max() + 1):
        rows = np.flatnonzero(index == i)
        block = noise[rows] if noise.ndim == 1 else noise[np.ix_(rows, rows)]
        std, modes, _ = _modes(block, True)
        start = len(labels)
        labels.extend([i] * modes.shape[1])
        factor[rows, start : len(labels)] = std[:, None] * modes
    # A zero-variance argument must remain exact even when the eigensolver
    # leaves a small component in its row of a correlated group.
    variance = noise if noise.ndim == 1 else noise.diagonal()
    factor[variance == 0] = 0
    return np.column_stack((factor[:, : len(labels)], effects)), np.asarray(
        labels, dtype=int
    )


def _curvature(model, curvature, x, adjusted, multipliers, scales):
    """Hessian of the scalar product of multipliers and conditions."""
    size = len(scales)
    if curvature is not None:
        h = _array(
            curvature(x.copy(), adjusted.copy(), multipliers.copy()), "curvature", (2,)
        )
        if h.shape != (size, size) or not np.allclose(h, h.T, rtol=1e-12, atol=0):
            raise ValueError(
                "Expected a symmetric Hessian in parameter and observation order"
            )
        return h

    def gradient(point):
        _, a, b = _evaluate(model, point[: len(x)], point[len(x) :], len(multipliers))
        return np.column_stack((a, b)).T @ multipliers

    q = np.r_[x, adjusted]
    steps = np.cbrt(_EPS) * np.maximum(abs(q), scales)
    h = np.empty((size, size))
    for j, step in enumerate(steps):
        plus, minus = q.copy(), q.copy()
        plus[j] += step
        minus[j] -= step
        h[:, j] = (gradient(plus) - gradient(minus)) / (plus[j] - minus[j])
    return (h + h.T) / 2


def _response(a, b, factor, hessian, score_root, scales, std):
    """Differentiate stationarity and closure on the feasible tangent space."""
    p, n = a.shape[1], b.shape[1]
    k = factor.shape[1]
    transform = np.zeros((p + n, p + k))
    transform[:p, :p] = np.diag(scales)
    transform[p:, p:] = -factor
    constraint = np.column_stack((a, b)) @ transform / std[:, None]
    curvature = transform.T @ hessian
    h = curvature @ transform
    h[p:, p:] += score_root.T @ score_root

    # A particular solution enforces the differentiated constraints.
    # Minimise the remaining quadratic on their null space.
    q, r = np.linalg.qr(constraint.T, mode="complete")
    m = len(a)
    derivative = -q[:, :m] @ np.linalg.solve(r[:m].T, b / std[:, None])
    free = q[:, m:]
    if free.size:
        reduced = free.T @ h @ free
        tol = 64 * _EPS * len(h) * max(1, np.linalg.norm(h, ord=np.inf))
        if np.linalg.eigvalsh(reduced)[0] <= tol:
            raise ValueError(
                "Expected positive curvature on the feasible tangent space"
            )
        rhs = free.T @ (curvature[:, p:] + h @ derivative)
        derivative -= free @ np.linalg.solve(reduced, rhs)

    gain = scales[:, None] * derivative[:p]
    observation_gain = np.eye(n) - factor @ derivative[p:]
    response = np.vstack((gain, observation_gain)) @ factor
    joint = response @ response.T
    if not all(np.isfinite(v).all() for v in (gain, observation_gain, joint)):
        raise FloatingPointError("Nonfinite adjustment gain or joint covariance")
    return gain, observation_gain, joint


def adjust_implicit_huber(
    model,
    initial,
    observations,
    covariance,
    *,
    groups=None,
    cutoff=_DEFAULT,
    shared=None,
    sources=None,
    units=None,
    max_iterations=200,
    rtol=1e-10,
    atol=1e-10,
    curvature=None,
):
    """Fit nonlinear conditions with Huber loss on physical error groups.

    Parameters
    ----------
    model : callable
        Given parameter and adjusted observation vectors (x, l), return
        conditions f(x, l) and Jacobians A and B as in ``adjust_implicit``.
        Require twice continuously differentiable conditions, full column
        rank of A and positive definite B C Bᵀ at each iteration.
    initial : array_like
        Starting parameters of shape (p,) near the desired solution.
    observations : array_like or sequence of ObservationVector
        Original values y of shape (n,). Centre large levels. With
        ``sources``, supply active blocks with globally unique IDs.
        Model arguments and covariance rows follow block order then
        vector order, in each vector's displayed unit.
    covariance : array_like
        Total covariance C of shape (n, n) in product units or independent
        variances of shape (n,) in squared units. Exact arguments have
        zero variance. Include each measurement only once.
    groups : sequence of str or int or mapping, optional
        One label per observation, including fixed arguments. Repeated
        labels share one weight. Default to one group per numerical row.
        For blocks supply a mapping covering every observation ID exactly.
    cutoff : float, array_like or mapping, default 1.345
        Positive dimensionless threshold, scalar or in group order of
        first appearance. A mapping must cover the distinct group labels
        exactly. Default 1.345. For labelled
        blocks choose a threshold explicitly for multi-row groups.
    sources : sequence of Source, optional
        Select known shared bases in column order instead of ``shared``.
        Use an empty sequence for no shared effects. Match by key with
        consistent name, status and basis width. Missing blocks contribute
        zero rows. Supply total covariance including these effects once.
    units : mapping, optional
        For blocks, check displayed Pint units by observation ID. Convert
        values and covariance together before calling the solver.
    shared : array_like of shape (n, k), optional
        Signed responses F to Gaussian unit sources already in C. Require
        C - FFᵀ positive semidefinite and block diagonal by group.
        An observation has no independent error if its entire remaining
        row and column vanish to roundoff. Allow 16 times k times float64
        machine epsilon times the sum of absolute source products per entry.
    max_iterations : int, default 200
        Maximum number of linearisations including the final check.
    rtol : float, default 1e-10
        Relative tolerance on parameters, source errors and group weights,
        strictly between zero and one.
    atol : float, default 1e-10
        Positive absolute tolerance in parameter units and in standard
        deviation units for source errors and condition closure.
    curvature : callable, optional
        Given x, l and condition multipliers λ, return the symmetric
        Hessian of λᵀf with parameters first, then observations, of shape
        (p + n, p + n). Default to centred differences of the supplied
        Jacobians. Provide analytic derivatives for restricted domains
        or scales unsuitable for numerical differentiation.

    Returns
    -------
    HuberImplicitAdjustment
        Local solution, source corrections, group diagnostics and
        first-order uncertainty in the original physical units.

    Raises
    ------
    TypeError, ValueError
        For invalid inputs, ill-posed conditions, a Huber cutoff within
        tolerance or insufficient positive curvature for propagation.
    ConvergenceError
        If updates and closure fail to converge.
    FloatingPointError
        For unrepresentable weights or uncertainty.

    Notes
    -----
    Write l = y - Lz with LLᵀ = C, using independent group factors
    followed by F. Minimise the sum of Huber losses on group norms of z
    and half the sum of squared Gaussian source offsets subject to
    f(x, l) = 0. At each linearisation [1]_ update the total corrections
    relative to y. Only the group precisions change, by the Huber rule
    [2]_ applied to externally scaled norms. Corrections to exact
    arguments remain zero.

    Differentiate stationarity of loss + λᵀf and closure, retaining the
    score derivative and the model curvature. Propagate C through these
    local gains. This gives neither a global minimum guarantee nor a
    sampling distribution across changes in the active groups.

    References
    ----------
    .. [1] Snow, K. (2026). Adjustment Computations, Ohio State University,
       section 8.9, Gauss-Helmert model.
       https://earthsciences.osu.edu/sites/default/files/2026-01/Adjustment_Computations_2026-01-05.pdf
    .. [2] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, equation 17.
       https://doi.org/10.1088/1361-6501/ad28ec

    Examples
    --------
    Four level readings in metres with unit standard uncertainty.

    >>> import numpy as np
    >>> from thegeodesy.analysis import adjust_implicit_huber
    >>> def level(x, l):
    ...     return x[0] - l, np.ones((4, 1)), -np.eye(4)
    >>> fit = adjust_implicit_huber(level, [0], [2, 2, 2, 8], [1]*4, cutoff=1)
    >>> fit.parameters.round(5).tolist()
    [2.33333]

    A signed error affects a gravity reading and a height. The condition
    uses a fixed gradient of one microgal per metre.

    >>> from thegeodesy import u
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.metrology import Quantity, Source
    >>> zero = Source("zero", True)
    >>> g = Quantity.from_responses([5] * u.uGal, {zero: [[1]]})
    >>> h = Quantity.from_responses([2] * u.m, {zero: [[-1]]})
    >>> blocks = [ObservationVector(["g"], g), ObservationVector(["h"], h)]
    >>> def difference(x, y):
    ...     return x - y[0] + y[1], [[1]], [[-1, 1]]
    >>> fit = adjust_implicit_huber(
    ...     difference, [3], blocks, [[2, -1], [-1, 2]],
    ...     groups={"h": 2, "g": 1}, sources=[zero],
    ... )
    >>> fit.parameters.tolist()
    [3.0]
    """
    _settings(max_iterations, rtol)
    if (
        not isinstance(atol, Real)
        or isinstance(atol, bool)
        or not np.isfinite(atol)
        or atol <= 0
    ):
        raise ValueError("Expected a finite positive atol")
    x = _array(initial, "initial parameters", (1,)).copy()
    if sources is None:
        if units is not None:
            raise ValueError("Supply units only with labelled blocks")
        y = _array(observations, "observations", (1,))
        partition = _partition(groups, len(y), 1.345 if cutoff is _DEFAULT else cutoff)
    else:
        if shared is not None:
            raise ValueError("Choose either sources or shared")
        y, partition, shared = labelled_inputs(
            observations, groups, cutoff, sources, units
        )
    c = _array(covariance, "covariance", (1, 2))
    n = len(y)
    if c.shape not in ((n,), (n, n)):
        raise ValueError("Observation covariance has the wrong shape")
    labels, index, limits = partition
    factor, mode = _group_modes(c, shared, index)
    z = np.zeros(factor.shape[1])
    k = len(mode)
    previous = np.ones(len(labels))
    count = None
    for iteration in range(1, max_iterations + 1):
        residuals = factor @ z
        adjusted = y - residuals
        f, a, b = _evaluate(model, x, adjusted, count)
        count = len(f)
        projected = b @ factor
        std = np.linalg.norm(projected, axis=1)
        bound = 8 * _EPS * n * np.linalg.norm(abs(b) @ abs(factor), axis=1)
        if np.any(std <= bound):
            raise ValueError("Expected positive definite condition covariance")

        # In source units the current precision is diagonal, with unit
        # entries for shared Gaussian effects. Solve for total errors.
        precision = np.ones_like(z)
        precision[:k] = previous[mode]
        weighted = projected / np.sqrt(precision)
        fit = adjust_linear(a, -b @ residuals - f, weighted @ weighted.T)
        multipliers = -fit.weighted_residuals
        candidate = (projected.T @ multipliers) / precision
        _, weights, _ = _loss(candidate[:k], mode, limits)
        if (
            np.all(abs(fit.parameters) <= atol + rtol * abs(x))
            and np.all(abs(candidate - z) <= atol + rtol * abs(z))
            and np.all(abs(f) <= atol * std)
            and np.all(abs(previous - weights) <= rtol * previous)
        ):
            iterations = iteration
            break
        x += fit.parameters
        z = candidate
        previous = weights
    else:
        raise ConvergenceError(max_iterations, "Huber Gauss-Helmert")

    radii, weights, objective = _loss(z[:k], mode, limits)
    _check_smooth(radii, limits, rtol)
    root = _score_root(np.eye(len(z)), z, mode, weights)
    scales = 1 / _column_norms(a / std[:, None])
    units = np.linalg.norm(factor, axis=1)
    units[units == 0] = 1
    hessian = _curvature(
        model, curvature, x, adjusted, multipliers, np.r_[scales, units]
    )
    gain, observation_gain, joint = _response(a, b, factor, hessian, root, scales, std)
    return HuberImplicitAdjustment(
        x,
        adjusted,
        residuals,
        z[k:],
        labels,
        radii,
        weights,
        float(objective + 0.5 * (z[k:] @ z[k:])),
        gain,
        observation_gain,
        joint,
        count - len(x),
        iterations,
        f,
    )
