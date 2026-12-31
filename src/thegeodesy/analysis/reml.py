"""Gaussian restricted likelihood on a fixed space of error contrasts."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction

import numpy as np
from scipy.optimize import nnls

from ._linear import _EPS, _check_values
from ._variance import VarianceDesign


def _value(value, unit):
    from thegeodesy.metrology import magnitude_in, u

    # A negative extended-precision magnitude can narrow to signed zero.
    # Check its original sign before unit conversion or binary64 rounding.
    quantity = isinstance(value, u.Quantity)
    magnitude = value.magnitude if quantity else value
    _check_values(magnitude)
    raw = np.asarray(magnitude)
    if raw.dtype.kind not in "fiu":
        raise TypeError("Expected a real numerical coefficient")
    if raw.ndim or not np.isfinite(raw):
        raise ValueError("Expected a finite scalar coefficient")
    if raw < 0:
        raise ValueError("Expected nonnegative coefficients")

    if quantity:
        if (1 * value.units).to_base_units().units != (1 * unit).to_base_units().units:
            raise ValueError("Incompatible coefficient unit")
        magnitude = magnitude_in(value, unit)
    number = float(magnitude)
    if not np.isfinite(number) or number < 0:
        raise ValueError("Expected finite nonnegative coefficients")
    if raw != 0 and number == 0:
        raise ValueError("Coefficient underflow during conversion")
    return number


def _vector(design, coefficients):
    if not isinstance(design, VarianceDesign):
        raise TypeError("Expected a VarianceDesign")
    if design.rank != len(design.labels):
        raise ValueError("Unidentifiable variance components")
    if not isinstance(coefficients, Mapping) or set(coefficients) != set(design.labels):
        raise ValueError("Supply one coefficient for each label")
    return np.array(
        [
            _value(coefficients[key], unit)
            for key, unit in zip(design.labels, design.units, strict=True)
        ]
    )


def _context(precision):
    """Keep caller rounding, exponent limits and traps out of the solve."""
    return localcontext(
        Context(
            prec=precision,
            rounding=ROUND_HALF_EVEN,
            Emin=-999999,
            Emax=999999,
            capitals=1,
            clamp=0,
            flags=[],
            traps=[InvalidOperation, DivisionByZero, Overflow],
        )
    )


def _whiten(design, theta, precision):
    """Whiten the original projected terms by high-precision LDLᵀ elimination."""
    with _context(precision):
        decimal = np.vectorize(Decimal.from_float, otypes=[object])
        shapes = decimal(design.projected)
        covariance = decimal(design.projected_fixed)
        for coefficient, shape in zip(theta, shapes, strict=True):
            covariance += Decimal.from_float(float(coefficient)) * shape
        n = len(covariance)
        transform = decimal(np.eye(n))
        for i in range(n):
            pivot = covariance[i, i]
            if pivot <= 0:
                raise ValueError("Covariance loses contrast support")
            below = covariance[i + 1 :, i] / pivot
            covariance[i + 1 :, i + 1 :] -= np.outer(below, covariance[i, i + 1 :])
            transform[i + 1 :] -= np.outer(below, transform[i])

        pivots = covariance.diagonal()
        y = transform @ decimal(design.projected_observations)
        # Combine both square-root factors before division. In particular
        # y_i² - D_i can vanish even for very large correlated inputs.
        products = np.outer(pivots, pivots)
        roots = np.vectorize(Decimal.sqrt, otypes=[object])(products)
        residual = (np.outer(y, y) - np.diag(pivots)) / roots
        columns = (transform @ shapes @ transform.T) / roots
        objective = sum(d.ln() + v * v / d for d, v in zip(pivots, y, strict=True)) / 2
        return objective, columns.reshape(len(theta), -1).T, residual.ravel()


def _evaluate(design, theta):
    fixed = design.projected_fixed
    components = design.projected
    covariance = fixed + np.einsum("i,ijk->jk", theta.astype(np.longdouble), components)
    if not np.isfinite(covariance).all():
        raise FloatingPointError("Rescale the covariance")
    # Scale before symmetrising so even subnormal entries survive averaging.
    # An even exponent gives an exact power of two for the square root.
    exponent = int(np.frexp(np.max(np.abs(covariance)))[1]) // 2
    scaled = np.ldexp(covariance, -2 * exponent)
    values = np.linalg.eigvalsh(((scaled + scaled.T) / 2).astype(float))
    if values[0] <= 16 * _EPS * len(values) * values[-1]:
        raise ValueError("Covariance loses contrast support")
    # Reserve digits for the largest possible quadratic term as well
    # as conditioning, cancellation and the final binary64 significand.
    peak = np.max(abs(design.projected_observations))
    bits = int(np.frexp(peak)[1]) - exponent
    precision = 64 + max(0, bits * 2 // 3)
    return _whiten(design, theta, precision)


def reml_objective(design, coefficients):
    """Evaluate the restricted negative log likelihood.

    Parameters
    ----------
    design : VarianceDesign
        Identifiable design returned by :func:`thegeodesy.analysis.variance_design`.
    coefficients : mapping
        One finite nonnegative scalar per label, as a quantity or a
        magnitude in the corresponding entry of ``design.units``. Each
        positive coefficient must remain finite and positive after
        conversion to binary64 in the design unit.

    Returns
    -------
    float
        Half the sum of log det(V) and zᵀ V⁻¹ z for z = K y and
        V = K C Kᵀ in the numerical observation units. The Gaussian
        constant r log(2π)/2 is omitted. Compare only for the same
        data, units and orthonormal support of dimension r.

    Raises
    ------
    TypeError, ValueError
        For invalid inputs or a smallest eigenvalue no larger than
        16 r times binary64 epsilon times the largest.
    """
    return float(_evaluate(design, _vector(design, coefficients))[0])


def _contract(columns, residual):
    """Finish all cancellations before converting the score to machine precision."""
    return (columns.T @ residual).astype(str).astype(np.longdouble)


def _score(columns, residual):
    with np.errstate(over="ignore"):
        return (_contract(columns, residual) / 2).astype(float)


def reml_score(design, coefficients):
    """Differentiate the restricted log likelihood at supplied coefficients.

    Parameters
    ----------
    design : VarianceDesign
        Identifiable model with fixed contrast support.
    coefficients : mapping
        Nonnegative scalars by label as for `reml_objective`.

    Returns
    -------
    ndarray
        Negative gradient of `reml_objective` in label order and reciprocal
        coefficient units, without truncation at a boundary. Derivatives outside the
        binary64 range are reported as signed infinities.

    Raises
    ------
    TypeError, ValueError
        For invalid coefficients, ambiguity or loss of support.
    """
    objective, columns, residual = _evaluate(design, _vector(design, coefficients))
    with _context(max(64, objective.adjusted() + 64)):
        return _score(columns, residual)


@dataclass(frozen=True, slots=True, eq=False)
class REMLFit:
    """Restricted likelihood result for a fixed contrast space.

    Attributes
    ----------
    design : VarianceDesign
        Original projection, labels and units.
    start, estimates : ndarray
        Initial and last accepted coefficients in label order and design
        units. Failed fits supply diagnostic iterates only.
    objective : float
        Value of `reml_objective` at the estimates.
    score : ndarray
        Log likelihood derivatives in reciprocal coefficient units,
        including any held coefficient.
    iterations : int
        Number of accepted steps.
    converged : bool
        Whether free coefficients meet the constrained score test.
    message : str
        Termination reason.
    parameter_covariance : ndarray or None
        Inverse expected information in products of coefficient units.
        Withheld for failures, profiles, boundaries (including roundoff in
        whitened contributions) and unstable or unrepresentable inversions,
        including loss of positive definiteness in output precision.
    """

    design: VarianceDesign
    start: np.ndarray
    estimates: np.ndarray
    objective: float
    score: np.ndarray
    iterations: int
    converged: bool
    message: str
    parameter_covariance: np.ndarray | None

    def profile(self, label, grid, *, max_iterations=100):
        """Refit all remaining coefficients at each specified value.

        Parameters
        ----------
        label : hashable
            Component to hold fixed.
        grid : iterable
            Nonnegative coefficients as for `reml_objective` in the selected unit.
        max_iterations : int, optional
            Positive update limit per refit.

        Returns
        -------
        tuple of REMLFit
            Independent refits in grid order. For successful points the
            deviance is twice the objective increase from this fit.
            If the fitted start loses support, retry with rescaled free
            coefficients. Failure to find a supported start gives infinite
            objective and undefined score. It does not establish that the
            profile has no feasible point.

        Raises
        ------
        TypeError, ValueError
            For a failed baseline, unknown label, invalid grid or limit.

        Examples
        --------
        Hold an extra height variance fixed in mm² and refit the common
        variance of two independent heights with known zero mean.

        >>> import numpy as np
        >>> from thegeodesy import u
        >>> from thegeodesy.analysis import variance_design
        >>> from thegeodesy.analysis.reml import fit_reml
        >>> shapes = {"a": np.eye(2), "b": np.diag([1, 0])}
        >>> d = variance_design(np.empty((2, 0)), [0, 10] * u.mm, shapes)
        >>> point, = fit_reml(d).profile("b", [1e16])
        >>> point.converged, round(float(point.estimates[0]), 6)
        (True, 100.0)
        """
        if not self.converged:
            raise ValueError("Profile requires a converged fit")
        index = self.design.labels.index(label)
        limit = _limit(max_iterations)
        results = []
        for value in grid:
            start = self.estimates.copy()
            start[index] = _value(value, self.design.units[index])
            try:
                start, state = _profile_start(self.design, start, index, self.estimates)
            except ValueError as exc:
                results.append(
                    REMLFit(
                        self.design,
                        start,
                        start.copy(),
                        np.inf,
                        np.full_like(start, np.nan),
                        0,
                        False,
                        str(exc),
                        None,
                    )
                )
            else:
                results.append(_solve(self.design, start, state, limit, index))
        return tuple(results)


def _profile_start(design, start, held, fitted):
    """Keep a supported warm start or balance contributions on the same space."""
    try:
        return start, _evaluate(design, start)
    except ValueError:
        pass

    free = np.arange(len(start)) != held
    if not free.any():
        raise ValueError("Fixed profile covariance loses contrast support")

    # Match Frobenius norms in observation variance units. If both known
    # contributions vanish, the common scale cannot affect conditioning.
    scales = design._scales.astype(np.longdouble)
    fixed = design.projected_fixed.astype(np.longdouble)
    # An exactly missing coordinate cannot be recovered by rescaling.
    if start[held] == 0:
        covered = fixed.any(axis=1) | design.projected[free].any(axis=(0, 2))
        if not covered.all():
            raise ValueError("Fixed profile loses a contrast support direction")

    level = max(np.hypot.reduce(fixed.ravel()), start[held] * scales[held])
    anchor = level or np.max(fitted * scales)
    trial = start.copy()
    # Overlap between shapes can make equal contributions ill-conditioned.
    # Search both sides down to the relative resolution of the support test.
    cutoff = 16 * _EPS * len(fixed)
    radius = int(np.ceil(-np.log2(cutoff))) if level else 0
    for power in range(radius + 1):
        for exponent in (power, -power) if power else (0,):
            weights = np.ldexp(anchor, exponent) / scales[free]
            trial[free] = np.minimum(weights, np.finfo(float).max)
            try:
                return trial, _evaluate(design, trial)
            except ValueError:
                continue
    raise ValueError("No profile start found with full contrast support")


def _limit(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("Expected a positive integer iteration limit")
    return int(value)


def _quadratic(columns, residual, theta, scales):
    """Reduce the scoring problem without passing a large null residual to NNLS."""
    basis = (columns.astype(str).astype(np.longdouble) / scales).astype(float)
    # For B = QR, the only relevant part of the target is Qᵀt.
    # Compute it from Rᵀ Qᵀt = Bᵀt after contracting in Decimal.
    triangular = np.linalg.qr(basis, mode="r")
    target = residual + columns @ np.array(
        [Decimal.from_float(float(x)) for x in theta]
    )
    rhs = _contract(columns, target) / scales
    for i, row in enumerate(triangular.T):
        rhs[i] = (rhs[i] - row[:i] @ rhs[:i]) / row[i]
    return triangular, rhs


def _target(basis, rhs, scales):
    """Rescale the homogeneous NNLS problem before the binary64 solve."""
    level = max(1, np.max(abs(rhs)))
    target, _ = nnls(basis, np.asarray(rhs / level, dtype=float))
    return target.astype(np.longdouble) * level / scales


def _boundary_step(design, theta, free, basis, scales, rhs, index, bound, precision):
    """Try one scoring refit with a weak component fixed at zero."""
    remaining = np.arange(len(scales)) != index
    trial = theta.copy()
    trial[free] = 0
    if remaining.any():
        try:
            target = _target(basis[:, remaining], rhs, scales[remaining])
        except RuntimeError:
            return None
        if np.any(target > np.finfo(float).max):
            return None
        trial[np.flatnonzero(free)[remaining]] = target
    try:
        state = _evaluate(design, trial)
    except ValueError:
        return None
    objective, columns, residual = state
    if objective > bound:
        return None
    shapes = columns[:, free]
    gradient = _contract(shapes, residual) / _scales(shapes)
    if np.all((abs(gradient) <= precision) | ((trial[free] == 0) & (gradient < 0))):
        return trial, state
    return None


def _parameter_covariance(inverse, scales):
    # Compute each distinct entry once, in products of coefficient units.
    rows, cols = np.triu_indices(len(scales))
    with np.errstate(over="ignore", under="ignore"):
        values = 2 * inverse[rows, cols] / scales[rows] / scales[cols]
        rounded = values.astype(float)
    if not np.isfinite(rounded).all() or np.any((values != 0) & (rounded == 0)):
        return None
    result = np.empty_like(inverse)
    result[rows, cols] = result[cols, rows] = rounded

    # Rounding can make a positive diagonal coexist with negative contrast
    # variance. Test the actual binary64 entries by exact Schur complements
    # so neither a subnormal pivot nor a change of units loses resolution.
    work = np.vectorize(Fraction, otypes=[object])(result)
    for i, pivot in enumerate(work.diagonal()):
        if pivot <= 0:
            return None
        column = work[i + 1 :, i]
        work[i + 1 :, i + 1 :] -= np.outer(column / pivot, column)
    return result


def _scales(columns):
    return np.hypot.reduce(columns.astype(str).astype(np.longdouble), axis=0)


def _solve(design, start, state, limit, held=None):
    with _context(max(64, state[0].adjusted() + 64)):
        return _iterate(design, start, state, limit, held)


def _iterate(design, start, state, limit, held):
    theta = start.copy()
    free = np.ones(len(theta), dtype=bool)
    if held is not None:
        free[held] = False
    covariance = None
    converged = False
    for iteration in range(limit + 1):
        objective, columns, residual = state
        score = _score(columns, residual)
        if not np.isfinite(float(objective)):
            message = "Non-finite objective"
            break
        scales = _scales(columns[:, free])
        gradient = _contract(columns[:, free], residual) / scales
        basis, rhs = (
            _quadratic(columns[:, free], residual, theta[free], scales)
            if len(scales)
            else (np.empty((0, 0)), None)
        )
        # A negative score at zero points outside the feasible region.
        contribution = theta[free] * scales
        feasible = np.where(theta[free] == 0, np.maximum(gradient, 0), gradient)
        tolerance = 1e-9
        rounding = Decimal.from_float(float(16 * _EPS))
        if np.all(abs(feasible) <= tolerance):
            # The inverse Gram matrix maps scaled score errors to errors
            # in whitened contributions. Correlation can amplify them.
            precision = min(tolerance, max(16, residual.size) * _EPS)
            gram = basis.T @ basis
            stable = len(scales) and np.linalg.cond(gram) < 1 / np.sqrt(_EPS)
            if stable:
                inverse = np.linalg.inv(gram)
                uncertainty = tolerance * abs(inverse).sum(axis=1)
                # Also test the zero face when the increment could be
                # lost on addition in the original contrast coordinates.
                # Only the refitted objective and feasible scores can
                # justify accepting that face.
                peaks = np.max(abs(design.projected[free]), axis=(1, 2))
                floor = _EPS * np.longdouble(np.max(abs(design.projected_fixed)))
                unresolved = theta[free].astype(np.longdouble) * peaks <= floor
                weak = ((contribution <= uncertainty) | unresolved) & (
                    gradient >= -tolerance
                )
                if np.any(weak):
                    tolerance = precision
                    step = None
                    for index in np.flatnonzero(weak & (theta[free] > 0)):
                        step = _boundary_step(
                            design,
                            theta,
                            free,
                            basis,
                            scales,
                            rhs,
                            index,
                            objective + rounding,
                            precision,
                        )
                        if step is not None:
                            break
                    if step is not None:
                        if iteration == limit:
                            message = "Iteration limit reached"
                            break
                        theta, state = step
                        continue
            if held is not None and theta[held] == 0:
                tolerance = precision
        if np.all(abs(feasible) <= tolerance):
            if not np.isfinite(score).all():
                message = "Non-finite score"
                break
            converged = True
            message = "Constrained score tolerance reached"
            if held is None and stable and np.all(contribution > precision):
                covariance = _parameter_covariance(inverse, scales)
            break
        if iteration == limit:
            message = "Iteration limit reached"
            break

        # Minimise the Fisher quadratic over feasible new coefficients.
        # In whitened coordinates its Hessian is half the column Gram matrix.
        try:
            target = _target(basis, rhs, scales)
        except RuntimeError:
            message = "Constrained scoring step failed"
            break
        # Compute the predicted decrease in whitened coordinates. A raw
        # derivative may overflow even for a finite scoring direction.
        gain = (gradient / 2) @ ((target - theta[free]) * scales)
        message = "Backtracking failed"
        for exponent in range(48):
            fraction = 0.5**exponent
            update = (1 - fraction) * theta[free] + fraction * target
            if np.any(update > np.finfo(float).max):
                continue
            trial = theta.copy()
            trial[free] = update
            if np.array_equal(trial, theta) or gain <= 0:
                break
            try:
                proposed = _evaluate(design, trial)
            except ValueError:
                continue
            if (
                proposed[0]
                <= objective - Decimal(str(1e-4 * fraction * gain)) + rounding
            ):
                theta, state = trial, proposed
                message = ""
                break
        if message:
            break
    return REMLFit(
        design,
        start,
        theta,
        float(objective),
        score,
        iteration,
        converged,
        message,
        covariance,
    )


def fit_reml(design, *, start=None, max_iterations=100):
    """Fit nonnegative variance coefficients by Gaussian Fisher scoring.

    Parameters
    ----------
    design : VarianceDesign
        Identifiable projected model. Its support stays fixed.
    start : mapping, optional
        Coefficients as for `reml_objective`. Defaults to one per label.
    max_iterations : int, optional
        Positive limit on scoring updates.

    Returns
    -------
    REMLFit
        Check convergence before using the estimates. A stationary point
        need not be a global maximum.

    Raises
    ------
    TypeError, ValueError
        For invalid inputs, ambiguity or a start that loses support.

    Notes
    -----
    For whitened data w and whitened shape A, the log likelihood
    score is (wᵀ A w - tr A)/2 by differentiation of `reml_objective`.
    Expected information for shapes A and B is tr(A B)/2. Solve the
    nonnegative quadratic approximation and halve the step until it
    retains support and sufficient decrease within rounding error.
    Require twice each feasible score divided by the shape Frobenius
    norm to be at most 1e-9 in absolute value. At zero only a positive
    score violates optimality. Near a weakly active bound or when
    profiling at zero, refine free scores to distinguish a small positive
    variance from roundoff in the whitened covariance. Use extended
    decimal precision for whitening, score contractions and objective
    comparisons when a large common term can obscure a small change.

    Examples
    --------
    Estimate the variance of independent synthetic heights in mm².

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import variance_design
    >>> from thegeodesy.analysis.reml import fit_reml
    >>> d = variance_design(np.ones((3, 1)), [0, 2, 4] * u.mm, {"h": np.eye(3)})
    >>> result = fit_reml(d)
    >>> result.converged, round(float(result.estimates[0]), 6)
    (True, 4.0)
    """
    if start is None and isinstance(design, VarianceDesign):
        start = dict.fromkeys(design.labels, 1.0)
    theta = _vector(design, start)
    return _solve(design, theta, _evaluate(design, theta), _limit(max_iterations))
