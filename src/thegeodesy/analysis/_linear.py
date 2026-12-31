"""Dense least squares in the caller's numerical units."""

from dataclasses import dataclass, field, fields
from fractions import Fraction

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
        of applying the precision matrix to those residuals. For a singular
        covariance the precision acts only on the stochastic subspace
        after conversion to correlation units.
    chi_square : float
        Weighted residual sum of squares. This is dimensionless for
        absolute observation covariance. With unit weights it has
        squared observation units.
    rank, degrees_of_freedom : int
        Number of identifiable parameters (including exact constraints)
        and stochastic residual degrees of freedom.
    null_space : ndarray of shape (p, p - rank)
        Orthonormal parameter directions left undetermined. In a free
        network use ``contrast`` to check estimability before reporting
        results. The representative solution has minimum Euclidean norm
        in the supplied parameter units.
    """

    parameters: np.ndarray
    gain: np.ndarray
    covariance: np.ndarray
    residuals: np.ndarray
    weighted_residuals: np.ndarray
    chi_square: float
    rank: int
    degrees_of_freedom: int
    null_space: np.ndarray
    _sensitivity_status: str = field(default="unsupported", repr=False, kw_only=True)

    def __setstate__(self, state):
        # Earlier results ended at null_space, with no information about
        # exact equations or discarded covariance modes.
        if len(state) == 9:
            state = (*state, "unsupported")
        if len(state) != len(fields(self)) or state[-1] not in (
            "regular",
            "unsupported",
            "underflow",
        ):
            raise ValueError("Invalid linear adjustment state")
        for entry, value in zip(fields(self), state, strict=True):
            object.__setattr__(self, entry.name, value)

    def sensitivity(self):
        """Return derivatives with respect to observations and design columns.

        Returns
        -------
        LinearSensitivity
            Observation gain, formal parameter covariance and access to
            design derivatives at fixed observation covariance. Each
            derivative uses the numerical units of the original fit.

        Raises
        ------
        ValueError
            Unless `adjust_linear` solved a full column rank problem
            without constraints, with positive definite covariance and
            all stochastic residual directions retained.
        FloatingPointError
            If a formal parameter variance is zero or subnormal, or
            weighted residual underflow is detected. Rescale the units
            of observations or parameters and repeat the adjustment.

        Notes
        -----
        With correlated errors a weighted residual can vanish through
        cancellation. Only subnormal entries and loss of the entire
        score can be detected reliably in that case.

        Examples
        --------
        Change the scale factors of two equally weighted readings.
        At unit scales the fitted mean is 3. Increasing the first scale
        changes the estimate twice as fast as increasing the second.

        >>> from thegeodesy.analysis import adjust_linear
        >>> fit = adjust_linear([[1], [1]], [2, 4])
        >>> local = fit.sensitivity()
        >>> local.gain.round(6).tolist()
        [[0.5, 0.5]]
        >>> local.design_gain(0).round(6).tolist()
        [[-2.0, -1.0]]
        """
        from ._sensitivity import LinearSensitivity

        if self._sensitivity_status == "unsupported":
            raise ValueError(
                "Design sensitivity requires an unconstrained full-rank fit "
                "with positive definite covariance and all residual directions"
            )
        # Underflow here can erase a representable design response when
        # multiplied by a large weighted residual.
        if not np.all(self.covariance.diagonal() >= np.finfo(float).tiny):
            raise FloatingPointError("Rescale the design to avoid variance underflow")
        if self._sensitivity_status == "underflow":
            raise FloatingPointError("Rescale to avoid weighted residual underflow")

        covariance = self.covariance.copy()
        return LinearSensitivity(
            self.gain.copy(),
            covariance,
            covariance,
            self.weighted_residuals.copy(),
            self.parameters.copy(),
        )

    @property
    def variance_factor(self):
        """Estimate the common variance scale from redundant observations.

        Interpret the supplied covariance as a cofactor matrix Q in
        C = σ₀² Q. For equal weights this is the residual mean square.
        Requires positive stochastic degrees of freedom and a correct
        mean model. An absolute covariance needs no rescaling.
        """
        if self.degrees_of_freedom <= 0:
            raise ValueError("No redundancy to estimate a variance factor")
        return self.chi_square / self.degrees_of_freedom

    @property
    def estimated_covariance(self):
        """Parameter covariance with estimated common scale, in product units."""
        with np.errstate(over="raise", invalid="raise"):
            return self.covariance * self.variance_factor

    def contrast(self, coefficients):
        """Return the estimate and formal variance of an identifiable contrast.

        Parameters
        ----------
        coefficients : array_like of shape (p,)
            Linear weights in target units per unit of each parameter.

        Returns
        -------
        estimate, variance : float
            Contrast in target units and its variance in squared units.

        Raises
        ------
        TypeError, ValueError
            For invalid coefficients or dependence on an unspecified datum.
        """
        weights = _array(coefficients, "contrast", (1,))
        if weights.shape != self.parameters.shape:
            raise ValueError("Supply one weight per parameter")
        # Allow backward error in the orthonormal basis. A coefficient
        # with exactly zero projection cannot mask another free direction.
        scale = np.max(abs(weights))
        scaled = weights / scale if scale else weights
        bound = 32 * _EPS * len(weights) * (abs(scaled) @ (self.null_space != 0))
        if np.any(abs(scaled @ self.null_space) > bound):
            raise ValueError("Contrast is not estimable with this datum")
        return float(weights @ self.parameters), float(
            weights @ self.covariance @ weights
        )


def _sensitivity_status(source, score, *, diagonal=False):
    # A full-rank precision factor can map only the zero vector to zero.
    # For independent observations this test applies to each row.
    if np.any((score != 0) & (np.abs(score) < np.finfo(float).tiny)):
        return "underflow"
    if diagonal:
        lost = np.any((score == 0) & (source != 0))
    else:
        lost = not np.any(score) and np.any(source)
    return "underflow" if lost else "regular"


def _check_values(value):
    if isinstance(value, (list, tuple)):
        for entry in value:
            _check_values(entry)
    else:
        _real(value)


def _array(value, name, ndim, *, allow_empty=False):
    _check_values(value)
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise TypeError(f"Expected real numerical {name}")
    array = np.asarray(raw, dtype=float)
    if (
        array.ndim not in ndim
        or (not allow_empty and not array.size)
        or not np.isfinite(array).all()
    ):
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
    return a, y, c, _rank_tolerance(a, rcond)


def _rank_tolerance(a, rcond):
    if rcond is None:
        rcond = _EPS * max(a.shape)
    elif not isinstance(rcond, (float, int, np.floating)) or not 0 < rcond < 1:
        raise ValueError("Expected 0 < rcond < 1")
    return rcond


def _cholesky(c):
    var = c if c.ndim == 1 else c.diagonal()
    if np.any(var <= 0):
        raise ValueError("Expected positive definite observation covariance")
    std = np.sqrt(var)
    if c.ndim == 1:
        return std

    corr = _correlation(c, std)
    spectrum = np.linalg.eigvalsh(corr)
    if spectrum[0] <= len(c) * _EPS * spectrum[-1]:
        raise ValueError(
            "Singular covariance. Expected positive definite observation covariance"
        )
    return std[:, None] * np.linalg.cholesky(corr)


def _correlation(c, std):
    corr = c / std[:, None] / std
    if not np.isfinite(corr).all() or np.max(abs(corr - corr.T)) > 8 * len(c) * _EPS:
        raise ValueError("Expected symmetric observation covariance")
    return corr


def _whiten(lower, values, *, transpose=False):
    if lower.ndim == 1:
        return values / (lower if values.ndim == 1 else lower[:, None])
    return solve_triangular(lower, values, lower=True, trans="T" if transpose else "N")


def _scaled_svd(design, scales, rcond, *, full=False):
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("Expected finite positive column scales")
    left, singular, right = np.linalg.svd(design / scales, full_matrices=full)
    rank = int(np.count_nonzero(singular > rcond * max(1.0, singular[0])))
    return left, singular, right, rank


def _decompose(design, scales, rcond):
    left, singular, right, rank = _scaled_svd(design, scales, rcond)
    if rank < design.shape[1]:
        raise RankError(rank, design.shape[1])
    return left, singular, right


def _column_norms(white):
    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(white, axis=0)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        norms = np.hypot.reduce(white, axis=0)
    norms[norms == 0] = 1
    return norms


def _refined_residuals(a, y, parameters, gain):
    """Preserve small closures before removing fitted roundoff."""
    return _refined_response(a, y, parameters, gain)[0]


def _refined_response(a, y, parameters, gain):
    """Return residuals and the exact sum of the applied parameter terms."""
    total = [Fraction(0) for _ in parameters]
    # Retain y - A(x + dx + ...) exactly. Rounding even one intermediate
    # remainder can change a closure that no later projection can restore.
    rows = [[(j, Fraction(float(row[j]))) for j in np.flatnonzero(row)] for row in a]
    sensitivities = [
        [(i, Fraction(float(row[i]))) for i in np.flatnonzero(row)] for row in gain
    ]
    remainder = [Fraction(float(value)) for value in y]
    correction = [Fraction(float(value)) for value in parameters]
    # A well-conditioned projection removes about 50 bits per step.
    # Bound the work even if the supplied gain barely contracts.
    final = False
    for _ in range(128):
        for j, term in enumerate(correction):
            total[j] += term
        for i, row in enumerate(rows):
            for j, coefficient in row:
                remainder[i] -= coefficient * correction[j]
        residuals = np.array([float(value) for value in remainder])
        if final or not residuals.any():
            break

        # Each parameter correction is a sum of products G[j,i] r[i].
        # Changing the unit of row i scales the factors inversely. Test
        # for cancellation in each sum at its own scale, so an unrelated
        # large residual cannot halt refinement. Retain the full products
        # to avoid underflow when row units span many orders of magnitude.
        final = True
        correction = []
        for row in sensitivities:
            terms = [weight * remainder[i] for i, weight in row]
            step = sum(terms)
            correction.append(step)
            if abs(step) * 2**52 > sum(map(abs, terms)):
                final = False
    return residuals, total


def adjust_linear(
    design,
    observations,
    covariance=None,
    *,
    rcond=None,
    column_scales=None,
    constraints=None,
    allow_singular=False,
    allow_rank_deficient=False,
):
    """Fit the linear Gauss-Markov model by ordinary or generalised least squares.

    Parameters
    ----------
    design : array_like of shape (n, p)
        Design matrix A. Entry (i, j) is in observation i's
        units per unit of parameter j. Supply finite real magnitudes
        throughout, converting physical quantities before calling.
    observations : array_like of shape (n,)
        Measured values y in row order. Subtract any known offsets first.
        Centre large common levels to preserve input precision. The ordinary
        solver retains exact row products and differences throughout
        residual refinement with the fitted gain.
    covariance : array_like of shape (n, n) or (n,), optional
        Observation covariance C in product units, or
        independent variances in squared units. The vector form avoids
        allocating a square observation matrix in the default solve.
        Positive definite unless explicitly allowing singular covariance.
        Omit for independent observations with equal weight in common
        units. Then covariance is reported at unit variance. For an
        unknown common variance use the result's ``variance_factor``
        and ``estimated_covariance`` with positive redundancy.
    rcond : float, optional
        Relative rank tolerance between zero and one, default
        max(n, p) times float64 machine epsilon. Retain singular values
        above rcond times the larger of one and the largest singular value
        of the scaled design.
    column_scales : array_like of shape (p,), optional
        Positive divisors for an additional rank check before whitening.
        Use norms of the uncancelled responses when a differenced column
        may contain only roundoff. By default only check the whitened
        design, scaling each column to unit norm. The optional check
        requires full geometric rank even with constraints.
    constraints : tuple of array_like, optional
        Exact parameter equations (H, d) of shapes (k, p) and (k,).
        Each row of H x = d must have compatible units. Consistent
        dependent constraints are permitted.
    allow_singular : bool, default False
        Accept positive semidefinite covariance. Zero-variance combinations
        of observations become exact equations, including closure of
        redundant differences. This does not fix a missing datum.
    allow_rank_deficient : bool, default False
        Allow unidentifiable parameters and retain the datum null space.
        Both options and exact constraints use a dense eigendecomposition.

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
        If the optional geometric check fails, or the constrained design
        lacks rank and a free solution was not requested.

    Notes
    -----
    In the Gauss-Markov model E[e] = 0 and C = σ₀² Q. If only the
    cofactor matrix Q is known, supply Q and estimate the common factor
    by the weighted residual sum of squares divided by the stochastic
    degrees of freedom. Ordinary least squares uses Q = I.

    For y = A x + e with covariance C = L Lᵀ, minimise the squared
    norm of L⁻¹(y - A x) [1]_. Compute the gain G = (L⁻¹ A)⁺ L⁻¹
    by a column-scaled singular value decomposition and triangular solves.
    The formal parameter covariance is G C Gᵀ. The correlation matrix
    must have smallest eigenvalue above n times machine epsilon times
    its largest eigenvalue.

    In the constrained solve write C = L Lᵀ using only positive modes.
    Stack the observations and exact equations as M x + E z = b, with
    M = [A; H], E = [L; 0] and b = [y; d], scaling the rows to remove
    units. Minimise zᵀz [2]_. For N spanning the left null space of M,
    solve Nᵀ E z = Nᵀ b for the minimum-norm z, then recover x from
    M x = b - E z. Verify closure of every row. The residual degrees of
    freedom are the rank of Nᵀ E. This keeps exact observation relations
    separate from missing parameter information. In this dense solve
    projected source singular values up to max(rcond, sqrt(m times
    machine epsilon)) times the Frobenius norm of E are treated as
    zero, since the projected variance is then at the input covariance
    rounding scale. Here m is the number of stacked rows.

    References
    ----------
    .. [1] Snow, K. (2026). Adjustment Computations, Ohio State University,
       section 3.8, table 3.9.
       https://earthsciences.osu.edu/sites/default/files/2026-01/Adjustment_Computations_2026-01-05.pdf

    .. [2] Anderson, E. et al. (1999). LAPACK Users' Guide, 3rd ed.,
       SIAM, Generalized Linear Least Squares (LSE and GLM) Problems.
       https://netlib.org/lapack/lug/node28.html

    Examples
    --------
    >>> from thegeodesy.analysis import adjust_linear
    >>> level = adjust_linear([[1], [1], [1]], [3, 5, 7])
    >>> round(level.parameters[0].item(), 6), round(level.variance_factor, 6)
    (5.0, 4.0)
    >>> round(level.estimated_covariance.item(), 6)
    1.333333
    >>> fit = adjust_linear([[1], [1]], [1, 5], [[4, 1], [1, 2]])
    >>> fit.parameters.round(6).tolist()
    [4.0]
    >>> fit.gain.round(6).tolist()
    [[0.25, 0.75]]

    >>> free = adjust_linear([[-1, 1]], [3], [4], allow_rank_deficient=True)
    >>> estimate, variance = free.contrast([-1, 1])
    >>> round(estimate, 6), round(variance, 6)
    (3.0, 4.0)
    """
    if covariance is None:
        covariance = np.ones(_array(observations, "observations", (1,)).size)
    a, y, c, rcond = _inputs(design, observations, covariance, rcond)
    n, p = a.shape
    if column_scales is not None:
        scales = _array(column_scales, "column scales", (1,))
        if scales.shape != (p,):
            raise ValueError("Supply one scale per design column")
        _decompose(a, scales, rcond)

    if not all(
        isinstance(flag, bool) for flag in (allow_singular, allow_rank_deficient)
    ):
        raise TypeError("Rank and covariance options must be Boolean")
    if constraints is not None or allow_singular or allow_rank_deficient:
        from ._constraints import constrained

        if constraints is not None and (
            not isinstance(constraints, tuple) or len(constraints) != 2
        ):
            raise ValueError("Supply constraints as (matrix, values)")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return constrained(
                a, y, c, constraints, allow_singular, allow_rank_deficient, rcond
            )

    lower = _cholesky(c)
    white = _whiten(lower, a)
    norms = _column_norms(white)
    left, singular, right = _decompose(white, norms, rcond)
    inverse = ((right.T / singular) @ left.T) / norms[:, None]
    gain = _whiten(lower, inverse.T, transpose=True).T
    with np.errstate(over="raise", invalid="raise"):
        parameters = gain @ y
        residuals = _refined_residuals(a, y, parameters, gain)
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
        np.empty((p, 0)),
        _sensitivity_status=_sensitivity_status(
            residuals, weighted, diagonal=c.ndim == 1
        ),
    )
