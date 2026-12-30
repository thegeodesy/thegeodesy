"""Huber adjustment in independent measurement blocks with shared effects."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np

from ._diagnostics import diagnose_linear
from ._implicit import ConvergenceError
from ._linear import _EPS, _array, _cholesky, _inputs, _whiten, adjust_linear
from ._sensitivity import _sensitivity


def _valid_label(g):
    return (isinstance(g, Integral) and not isinstance(g, bool)) or (
        isinstance(g, str) and g and g.strip() == g
    )


def _partition(groups, n, cutoff):
    if groups is None:
        groups = range(n)
    if isinstance(groups, str | bytes | Set | Mapping):
        raise TypeError("Supply ordered group labels")
    labels = tuple(groups)
    if len(labels) != n or not all(_valid_label(g) for g in labels):
        raise ValueError("Supply one integer or non-blank string group per observation")
    keys = tuple(dict.fromkeys(labels))
    numbers = {g: i for i, g in enumerate(keys)}
    index = np.array([numbers[g] for g in labels])
    if isinstance(cutoff, Mapping):
        if not all(map(_valid_label, cutoff)) or set(cutoff) != set(keys):
            raise ValueError("Supply cutoff keys matching the group labels exactly")
        cutoff = [_array(cutoff[key], "cutoff", (0,)).item() for key in keys]
    c = _array(cutoff, "cutoff", (0, 1))
    if not c.ndim:
        c = np.full(len(keys), c)
    if c.shape != (len(keys),) or np.any(c <= 0):
        raise ValueError("Supply a positive cutoff per group")
    return keys, index, c.copy()


def _settings(max_iterations, rtol):
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, Integral)
        or max_iterations < 1
    ):
        raise ValueError("Expected a positive integer max_iterations")
    if not isinstance(rtol, Real) or not 0 < rtol < 1:
        raise ValueError("Expected 0 < rtol < 1")


def _noise(c, shared, index, *, allow_singular=False):
    n = len(index)
    if shared is None:
        effects = np.empty((n, 0))
        noise = c.copy()
    else:
        effects = _array(shared, "shared effects", (2,)).copy()
        if len(effects) != n:
            raise ValueError("Expected one shared effect row per observation")
        noise = (np.diag(c) if c.ndim == 1 else c) - effects @ effects.T
    if noise.ndim == 2:
        if shared is None:
            std = np.sqrt(abs(c.diagonal()))
            tol = 16 * _EPS * std[:, None] * std
        else:
            # C and FFᵀ can sum the same source products in different
            # orders. Disjoint sources contribute no cancellation error.
            scale = abs(effects)
            tol = 16 * _EPS * effects.shape[1] * (scale @ scale.T)
        small = abs(noise) <= tol
        outside = index[:, None] != index
        if not np.all(small[outside]):
            raise ValueError(
                "Cross-group covariance requires shared effects or a common group"
            )
        noise[outside] = 0

        if allow_singular and shared is not None:
            # A zero variance requires a zero row and column. Leave any
            # resolvable covariance for the semidefinite factorisation.
            wholly_shared = small.all(axis=0) & small.all(axis=1)
            noise[wholly_shared, :] = 0
            noise[:, wholly_shared] = 0
    return noise, effects


def _loss(white, index, cutoff):
    radii = np.zeros_like(cutoff)
    np.hypot.at(radii, index, white)
    bounded = np.minimum(radii, cutoff)
    weights = cutoff / np.maximum(radii, cutoff)
    cost = bounded @ (radii - 0.5 * bounded)
    if not np.isfinite(cost) or not np.all(weights > 0):
        raise FloatingPointError("Nonfinite Huber loss or unrepresentable weight")
    return radii, weights, float(cost)


@dataclass(frozen=True, slots=True)
class _Problem:
    design: np.ndarray
    observations: np.ndarray
    covariance: np.ndarray
    lower: np.ndarray
    shared: np.ndarray
    index: np.ndarray
    cutoff: np.ndarray
    rcond: float
    column_scales: np.ndarray | None
    rtol: float
    max_iterations: int
    independent: np.ndarray | None

    def system(self):
        """Append the Gaussian source equations below the whitened data."""
        z = np.column_stack((self.design, self.shared))
        k = self.shared.shape[1]
        return np.vstack(
            (_whiten(self.lower, z), np.eye(k, z.shape[1], k=self.design.shape[1]))
        )


@dataclass(frozen=True, slots=True, eq=False)
class HuberAdjustment:
    """Linear Huber fit with external scales and labelled measurement groups.

    Attributes
    ----------
    parameters : ndarray of shape (p,)
        Estimates in design order and parameter units.
    residuals : ndarray of shape (n,)
        Observed minus fitted values y - Ax in original units, including
        any fitted source effects.
    source_offsets : ndarray of shape (k,)
        Fitted amplitudes of shared sources in standard deviation units.
    groups : tuple
        Distinct group labels in first appearance order.
    radii, weights : ndarray
        Whitened residual norms after removing the shared effects and
        dimensionless precision multipliers in group order. A small weight
        does not establish a faulty reading.
    objective : float
        Sum of Huber losses and half the squared source offsets.
    iterations : int
        Number of weighted solves including the initial quadratic fit.
    """

    parameters: np.ndarray
    residuals: np.ndarray
    source_offsets: np.ndarray
    groups: tuple
    radii: np.ndarray
    weights: np.ndarray
    objective: float
    iterations: int
    _problem: _Problem = field(repr=False)

    def sensitivity(self):
        """Propagate observation errors through the local Huber solution.

        Returns
        -------
        HuberSensitivity
            Observation gain, propagated covariance and access to design
            derivatives, holding scales, grouping and source effects fixed.

        Raises
        ------
        ValueError
            At a Huber cutoff within numerical or iteration tolerance.
        RankError
            When the local curvature loses rank, for example on a flat
            interval of minima.

        Notes
        -----
        Differentiate the score including its changing weights. For a
        whitened block residual u with norm d and cutoff c the derivative
        is I below c and (c/d)(I - uuᵀ/d²) above c. Hence a clipped
        singleton has zero local slope. The Gaussian source penalty
        retains unit curvature. For the resulting gain G report GCGᵀ.

        Examples
        --------
        >>> from thegeodesy.analysis import adjust_huber
        >>> fit = adjust_huber([[1]]*5, [0, 0, 0, 0, 4], [1]*5, cutoff=1)
        >>> fit.sensitivity().gain.round(6).tolist()
        [[0.25, 0.25, 0.25, 0.25, 0.0]]
        """
        return _sensitivity(self)

    def refit(self, samples):
        """Repeat the complete fit for simulated sets of observations.

        Parameters
        ----------
        samples : array_like of shape (r, n)
            One realisation per row in original units and observation
            order. Supply complete values including fitted signal, any
            simulated shared effects, noise and injected faults.

        Returns
        -------
        ndarray of shape (r, p)
            Parameter samples in parameter units. Each row uses the
            original design, covariance, group labels, cutoffs and
            solver settings, with its own iterated weights.

        Raises
        ------
        TypeError, ValueError
            For invalid or nonfinite samples.
        ConvergenceError
            If any fit fails. Failed samples are never silently omitted.

        Examples
        --------
        >>> import numpy as np
        >>> from thegeodesy.analysis import adjust_huber
        >>> fit = adjust_huber([[1]]*5, [0]*5, [1]*5, cutoff=1)
        >>> draws = np.random.default_rng(42).normal(size=(50, 5))
        >>> fit.refit(draws).shape
        (50, 1)
        """
        p = self._problem
        values = _array(samples, "samples", (2,))
        if values.shape[1] != len(p.index):
            raise ValueError("Expected one column per observation")
        groups = [self.groups[i] for i in p.index]
        return np.stack(
            [
                _adjust_huber(
                    p.design,
                    row,
                    p.covariance,
                    groups=groups,
                    cutoff=p.cutoff,
                    shared=p.shared if p.shared.shape[1] else None,
                    independent=p.independent,
                    column_scales=p.column_scales,
                    max_iterations=p.max_iterations,
                    rtol=p.rtol,
                    rcond=p.rcond,
                ).parameters
                for row in values
            ]
        )

    def diagnostics(self, patterns=None, *, targets=None, alpha=0.05, power=0.8):
        """Test shifts against the original quadratic reference fit.

        Parameters
        ----------
        patterns, targets : array_like, optional
            Signed fault columns and parameter contrasts in the units
            of ``diagnose_linear``. Both default to identity matrices.
        alpha, power : float, optional
            Family false-alarm bound and detection probability, default
            0.05 and 0.8.

        Returns
        -------
        FaultDiagnostics
            Gaussian reference tests using all rows and the known total
            covariance before adaptive weighting.
        """
        p = self._problem
        return diagnose_linear(
            p.design,
            p.observations,
            p.covariance,
            patterns,
            targets=targets,
            alpha=alpha,
            power=power,
        )

    def leave_group_out(self, group):
        """Refit without one group to measure its influence on a target.

        Parameters
        ----------
        group : str or int
            One label from ``groups``. Omit all its measurements together.

        Returns
        -------
        HuberAdjustment
            New fit in retained row order. Compare its parameters with
            the full fit in the same datum. All weights are recomputed.

        Raises
        ------
        ValueError
            If the group is absent, no data remain or rank is lost.
        ConvergenceError
            If the reduced fit fails to converge.
        """
        p = self._problem
        if not _valid_label(group) or group not in self.groups or len(self.groups) == 1:
            raise ValueError("Select one group and retain at least one other")
        omitted = self.groups.index(group)
        keep = p.index != omitted
        c = p.covariance
        return _adjust_huber(
            p.design[keep],
            p.observations[keep],
            c[keep] if c.ndim == 1 else c[np.ix_(keep, keep)],
            groups=[self.groups[i] for i in p.index[keep]],
            shared=p.shared[keep] if p.shared.shape[1] else None,
            independent=None
            if p.independent is None
            else p.independent[np.ix_(keep, keep)],
            cutoff=np.delete(p.cutoff, omitted),
            column_scales=p.column_scales,
            max_iterations=p.max_iterations,
            rtol=p.rtol,
            rcond=p.rcond,
        )


def adjust_huber(
    design,
    observations,
    covariance,
    *,
    groups=None,
    cutoff=1.345,
    max_iterations=200,
    rtol=1e-10,
    rcond=None,
    column_scales=None,
    shared=None,
):
    """Fit a linear model with one Huber loss per independent error group.

    Parameters
    ----------
    design, observations : array_like
        Full column rank design A of shape (n, p) and values y of shape
        (n,) in matching row order. Use the numerical units of
        ``adjust_linear``. Centre large common levels first.
    covariance : array_like
        Known total covariance C of shape (n, n) in product units or
        independent variances of shape (n,) in squared observation units.
    groups : sequence of str or int, optional
        One label per observation. Repeated labels receive one weight.
        The default gives each row its own group. Group by physical
        failure mechanism. One group for all data without shared effects
        leaves the least-squares estimate unchanged.
    cutoff : float, array_like or mapping, default 1.345
        Positive dimensionless threshold, scalar or one per group in
        first appearance order. A mapping must give one threshold for every
        distinct label and no others. The scalar default is a tuning choice
        for individual readings. Choose thresholds for the dimensions
        of vector groups separately.
    max_iterations : int, default 200
        Maximum number of weighted fits, including the first.
    rtol : float, default 1e-10
        Relative tolerance on all positive weights, between zero and one.
    rcond, column_scales : optional
        Rank tolerance and optional geometric scales as in ``adjust_linear``.
    shared : array_like of shape (n, k), optional
        Signed responses F in observation units to independent standard
        normal sources already in C. The remaining covariance C - FFᵀ
        must be positive definite and block diagonal by group. The
        roundoff allowance between groups is proportional to the sum of
        absolute source products for the two rows. By default there are
        no shared sources.

    Returns
    -------
    HuberAdjustment
        Estimates, observed minus fitted residuals and group diagnostics.

    Raises
    ------
    TypeError, ValueError
        For invalid inputs, rank loss or incompatible covariance.
    ConvergenceError
        If weights fail to stabilise within the requested limit.

    Notes
    -----
    Write y = Ax + Fz + e. Minimise zᵀz/2 + sum loss(d) with one distance
    d = ‖L⁻¹e‖ per group, where LLᵀ is its residual noise covariance.
    For d ≤ c use loss(d) = d²/2, otherwise c(d - c/2). Each iteration
    multiplies group precision by min(1, c/d), with unit weight at zero.
    We extend the scalar Huber weight [1]_ (equation 17) to group radii
    using fixed external scales in place of estimated residual scales.
    The Gaussian source penalty stays quadratic. High leverage can mask
    a fault. Converged weights alone do not imply a unique minimum.

    References
    ----------
    .. [1] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, §3.
       https://doi.org/10.1088/1361-6501/ad28ec

    Examples
    --------
    Four independent differences in µGal with unit standard uncertainty.

    >>> from thegeodesy.analysis import adjust_huber
    >>> fit = adjust_huber([[1]]*4, [1, 1, 1, 9], [1]*4, cutoff=1)
    >>> fit.parameters.round(6).tolist()
    [1.333333]
    """
    return _adjust_huber(
        design,
        observations,
        covariance,
        groups=groups,
        cutoff=cutoff,
        shared=shared,
        independent=None,
        max_iterations=max_iterations,
        rtol=rtol,
        rcond=rcond,
        column_scales=column_scales,
    )


def _adjust_huber(
    design,
    observations,
    covariance,
    *,
    groups,
    cutoff,
    shared,
    independent,
    max_iterations,
    rtol,
    rcond,
    column_scales,
):
    """Fit with total covariance and optionally a separate residual covariance."""
    _settings(max_iterations, rtol)
    a, y, c, rcond = _inputs(design, observations, covariance, rcond)
    n, p = a.shape
    keys, index, limits = _partition(groups, n, cutoff)
    with np.errstate(over="raise", invalid="raise"):
        if independent is None:
            noise, effects = _noise(c, shared, index)
        else:
            # With labelled sources we know the residual covariance before
            # adding F Fᵀ. Test group independence at the residual scale.
            noise, _ = _noise(independent, None, index)
            effects = shared
    lower = _cholesky(noise)
    problem = _Problem(
        a.copy(),
        y.copy(),
        c.copy(),
        lower,
        effects,
        index,
        limits,
        rcond,
        None if column_scales is None else np.array(column_scales, copy=True),
        rtol,
        max_iterations,
        independent,
    )
    k = effects.shape[1]
    if independent is not None and n == p:
        # A full-rank square design interpolates y. This attains zero
        # loss with z = 0 regardless of how large the responses are.
        exact = adjust_linear(a, y, rcond=rcond, column_scales=column_scales)
        return HuberAdjustment(
            exact.parameters,
            exact.residuals,
            np.zeros(k),
            keys,
            np.zeros(len(keys)),
            np.ones(len(keys)),
            0.0,
            1,
            problem,
        )
    if column_scales is not None:
        # A separately resolved noise model can have a singular rounded
        # total covariance even when each measurement block has full rank.
        scale_covariance = c if independent is None else noise
        adjust_linear(a, y, scale_covariance, rcond=rcond, column_scales=column_scales)
    matrix = problem.system()
    system_rcond = rcond
    if independent is not None:
        # A source almost parallel to the design can lose the curvature
        # from its unit penalty. Keep a six-bit margin above the
        # inner-product rounding scale for squared singular values.
        system_rcond = max(rcond, np.sqrt(64 * matrix.shape[0] * _EPS))
    values = np.concatenate((_whiten(lower, y), np.zeros(k)))
    previous = np.ones(len(keys))
    for iteration in range(1, max_iterations + 1):
        var = np.concatenate((1 / previous[index], np.ones(k)))
        fit = adjust_linear(matrix, values, var, rcond=system_rcond)
        x, z = fit.parameters[:p], fit.parameters[p:]
        residuals = y - a @ x
        radii, weights, objective = _loss(fit.residuals[:n], index, limits)
        if np.all(abs(previous - weights) <= rtol * previous):
            return HuberAdjustment(
                x,
                residuals,
                z,
                keys,
                radii,
                weights,
                float(objective + 0.5 * (z @ z)),
                iteration,
                problem,
            )
        previous = weights
    raise ConvergenceError(max_iterations, "Huber")


def adjust_huber_observations(
    design,
    observations,
    *,
    groups,
    sources=(),
    cutoff=1.345,
    max_iterations=200,
    rtol=1e-10,
    rcond=None,
    column_scales=None,
):
    r"""Fit labelled observations with signed shared uncertainty responses.

    Parameters
    ----------
    design : array_like of shape (n, p)
        Rows in observation order, mapping parameters to the nominal
        unit of the observations.
    observations : thegeodesy.data.ObservationVector
        Unmasked measurements with known covariance. To exclude rows,
        pass the active vector and subset the design and groups together.
    groups : mapping
        Exactly one integer or nonempty string without outer whitespace
        per observation ID. Mapping order is immaterial.
    sources : ordered iterable of thegeodesy.metrology.Source, optional
        Distinct known sources present in the measurements. Each supplies
        its original signed columns in order. By default none are shared.
    cutoff : float, array_like or mapping, default 1.345
        Positive dimensionless limits as in `adjust_huber`. Group order
        follows first appearance in the observation vector.
    max_iterations, rtol, rcond, column_scales : optional
        Iteration and rank controls as in `adjust_huber`. With shared
        sources the augmented fit also checks numerical separation of
        the fitted parameters and the source amplitudes.

    Returns
    -------
    HuberAdjustment
        Residuals in nominal units and standardised offsets in the
        requested source and column order. Use nominal units for refits.

    Raises
    ------
    TypeError, ValueError
        For invalid labels, masks, sources or numerical inputs, including
        residual covariance that is not positive definite within groups
        or has correlations between groups.
    RankError
        If the design or the augmented weighted system loses rank.
    ConvergenceError
        If the iteration limit is reached.

    Notes
    -----
    Independent standardised source coordinates have identity covariance,
    so concatenating their responses F contributes F Fᵀ to the total
    covariance. Form the residual covariance directly from the remaining
    responses to avoid subtracting nearly equal matrices. Each shared
    source then enters the model exactly once, with a unit Gaussian penalty.
    Select sources by identity. Equal display names need not identify the
    same error. The caller decides which observations share a possible
    fault and must keep dependent observations in the same group after
    accounting for the selected shared effects.

    With shared sources and a square full-rank design, the solution
    :math:`x=A^{-1}y` and zero source offsets give zero loss. For an
    overdetermined fit with k shared columns, require each relative
    singular value of the scaled weighted system to exceed
    :math:`8\sqrt{(n+k)\epsilon}`, where ε is binary64 machine
    epsilon. This allows a factor of 64 above the rounding
    scale of an inner product in the curvature. Near this limit the
    fitted parameters and source offsets can still lose precision.
    Gaussian diagnostics require a numerically positive definite total
    covariance.

    Examples
    --------
    Four synthetic readings have a common zero error. Assign a lower
    cutoff to the final reading using its group label.

    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import adjust_huber_observations
    >>> from thegeodesy.data import ObservationVector
    >>> from thegeodesy.metrology import Quantity
    >>> zero = Quantity(0 * u.mm, uncertainty=2, name="zero")
    >>> readings = Quantity([1, 1, 1, 9] * u.mm, uncertainty=1) + zero
    >>> rows = ObservationVector(["a", "b", "c", "d"], readings)
    >>> fit = adjust_huber_observations(
    ...     [[1]] * 4, rows, groups={"d": 4, "b": 2, "c": 3, "a": 1},
    ...     sources=tuple(zero.responses), cutoff={4: 1, 3: 2, 2: 2, 1: 2},
    ... )
    >>> round(float(fit.parameters[0]), 6)
    1.333333
    """
    from thegeodesy.data import ObservationVector
    from thegeodesy.metrology import Quantity, Source

    if not isinstance(observations, ObservationVector):
        raise TypeError("Supply an ObservationVector")
    if any(observations.mask):
        raise ValueError("Use active observations with matching design and groups")
    if not isinstance(groups, Mapping):
        raise TypeError("Supply groups keyed by observation ID")
    if set(groups) != set(observations.ids):
        raise ValueError("Group keys must match observation IDs exactly")
    labels = tuple(groups[key] for key in observations.ids)

    values = observations.values
    if isinstance(sources, str | bytes | Mapping | Set) or np.ma.isMaskedArray(sources):
        raise TypeError("Supply an ordered sequence of sources")
    sources = tuple(sources)
    if not all(isinstance(source, Source) for source in sources):
        raise TypeError("Expected Source objects")
    if len(set(sources)) != len(sources):
        raise ValueError("Supply distinct sources")
    shared = independent = None
    if sources:
        responses = values.responses
        if any(source not in responses or not source.known for source in sources):
            raise ValueError("Shared sources must be present and known")
        shared = np.hstack([responses.pop(source).toarray() for source in sources])
        remaining = Quantity.from_responses(values.nominal, responses)
        independent = remaining.covariance(remaining).magnitude
    covariance = values.covariance(values).magnitude

    return _adjust_huber(
        design,
        values.nominal.magnitude,
        covariance,
        groups=labels,
        cutoff=cutoff,
        shared=shared,
        independent=independent,
        max_iterations=max_iterations,
        rtol=rtol,
        rcond=rcond,
        column_scales=column_scales,
    )
