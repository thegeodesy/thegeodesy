"""Signed fault responses and optional Gaussian tests for a fixed linear fit."""

from dataclasses import dataclass, fields
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from scipy.linalg import lu, solve_triangular
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from ._linear import (
    _EPS,
    LinearAdjustment,
    _array,
    _cholesky,
    _column_norms,
    _inputs,
    _refined_residuals,
    _refined_response,
    _whiten,
    adjust_linear,
)


@dataclass(frozen=True, slots=True, eq=False)
class FaultDiagnostics:
    """Effects of m specified additive faults on n observations and t targets.

    Attributes
    ----------
    leverage : ndarray of shape (n,)
        Diagonal of the fitted-value map in observation order. With
        correlated errors entries need not lie between zero and one.
    observable : ndarray of shape (m,)
        Whether each pattern leaves a distinguishable residual in the
        original observation coordinates.
    amplitude : ndarray of shape (m,)
        Signed least-squares estimate in each pattern's amplitude unit.
        NaN for invisible shifts.
    standard_error, score : ndarray of shape (m,)
        Standard uncertainty of the amplitude and dimensionless ratio
        of amplitude to uncertainty. Both are NaN for invisible shifts
        or a working metric.
    influence : ndarray of shape (t, m)
        Signed target change per unit injected shift, including shifts
        that are invisible to the residual test.
    detectable : ndarray of shape (m,)
        Absolute shift giving the requested detection probability in
        the two-sided test. Infinite for invisible shifts and NaN for
        visible shifts with a working metric.
    critical : float
        Two-sided normal cutoff for the declared test, NaN with a
        working metric.
    flagged : ndarray of shape (m,)
        Observable candidates exceeding the cutoff. All False with a
        working metric. A flag alone cannot justify deletion.
    global_pvalue : float
        Upper tail probability of the quadratic fit statistic under the
        specified null model. NaN with no redundancy or a working metric.
    residual_response : ndarray of shape (n, m)
        Signed change in observed minus fitted values per unit amplitude,
        in the original row units. Zero for invisible shifts.
    redundancy : ndarray of shape (m,)
        Fraction of each pattern's squared weighted length left in its
        residual response. Zero for an invisible or zero pattern.
    visibility : ndarray of shape (m,)
        Weighted length of each residual response. In inverse amplitude
        units for known covariance. Its scale depends on the metric.
    degrees_of_freedom : int
        Residual degrees of freedom of the reference fit, n - p.
    covariance_kind, test : str
        Covariance interpretation and test scope supplied to
        ``diagnose_linear``. Earlier saved results lack the response,
        redundancy, visibility and degrees of freedom (all None).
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
    residual_response: np.ndarray | None = None
    redundancy: np.ndarray | None = None
    visibility: np.ndarray | None = None
    degrees_of_freedom: int | None = None
    covariance_kind: str = "known"
    test: str = "family"

    def __setstate__(self, state):
        entries = fields(self)
        if len(state) == 10:
            state = (*state, *(entry.default for entry in entries[10:]))
        if len(state) != len(entries):
            raise ValueError("Invalid fault diagnostics state")
        for entry, value in zip(entries, state, strict=True):
            object.__setattr__(self, entry.name, value)


def _verified_residuals(fit, a, y, lower):
    """Check the GLS identities and return the whitened residuals."""
    n, p = a.shape
    if not isinstance(fit, LinearAdjustment):
        raise TypeError("Expected a LinearAdjustment")
    if (
        fit._sensitivity_status not in ("regular", "underflow")
        or isinstance(fit.rank, bool)
        or not isinstance(fit.rank, Integral)
        or isinstance(fit.degrees_of_freedom, bool)
        or not isinstance(fit.degrees_of_freedom, Integral)
        or fit.rank != p
        or fit.degrees_of_freedom != n - p
    ):
        raise ValueError("Expected an unconstrained full-rank adjustment")

    for name, shape in (
        ("gain", (p, n)),
        ("parameters", (p,)),
        ("covariance", (p, p)),
        ("residuals", (n,)),
        ("weighted_residuals", (n,)),
        ("null_space", (p, 0)),
    ):
        value = getattr(fit, name)
        if not isinstance(value, np.ndarray) or value.shape != shape:
            raise ValueError(f"Invalid adjustment {name} shape")
        _array(value, name, (len(shape),), allow_empty=True)
    if (
        not isinstance(fit.chi_square, Real)
        or isinstance(fit.chi_square, bool)
        or not 0 <= fit.chi_square < np.inf
    ):
        raise ValueError("Invalid adjustment chi_square")

    def check(name, difference, scale, *, roundoff=0.0):
        limit = 64 * n * _EPS * scale + roundoff
        if not np.all(np.isfinite(limit) & (abs(difference) <= limit)):
            raise ValueError(f"Inconsistent adjustment {name}")

    # In whitened coordinates K D = I and K = V Dᵀ characterise the
    # least-squares inverse. A left inverse alone can be an oblique fit.
    # Norms allow for cancellation and the units of each parameter.
    g = fit.gain
    k = g * lower if lower.ndim == 1 else g @ lower
    d = _whiten(lower, a)
    kn = np.hypot.reduce(k, axis=1)
    dn = np.hypot.reduce(d, axis=0)
    v = fit.covariance
    defect = g @ a - np.eye(p)
    # GA is evaluated before whitening. The contrast solver eliminates
    # parameters in marginal standard deviation units. In those units
    # each row of the design pseudoinverse has minimum norm among left
    # inverses, so the corresponding row of G diag(std) bounds it.
    std = lower if lower.ndim == 1 else np.hypot.reduce(lower, axis=1)
    marginal = np.hypot.reduce(g * std, axis=1)
    design = np.hypot.reduce(a / std[:, None], axis=0)
    gain_scale = np.outer(kn, dn) + abs(g) @ abs(a)
    if lower.ndim == 2:
        # The triangular substitution forming D can cancel even when
        # the resulting column has a small norm.
        terms = abs(a) + abs(lower) @ abs(d)
        gain_scale += np.outer(
            kn, np.hypot.reduce(terms / lower.diagonal()[:, None], axis=0)
        )
    check("gain", defect, gain_scale + np.outer(marginal, design))
    # A large gain can make the rounding allowance exceed one. Require
    # a contraction in scaled parameter coordinates to certify full rank.
    if np.linalg.norm(dn[:, None] * defect / dn, ord=np.inf) >= 1:
        raise ValueError("Cannot verify full rank with this adjustment gain")
    # Bound products before cancellation in GL. An independent dense
    # factorisation also perturbs C at the scale of its factors.
    products = abs(k) if lower.ndim == 1 else abs(g) @ abs(lower)
    bound = np.hypot.reduce(products, axis=1)
    check("covariance", v - k @ k.T, np.outer(bound, bound))
    # Whitening subtracts the predictable part of each row before
    # dividing by its conditional standard deviation. An independent
    # mode decomposition incurs error on the marginal scale instead.
    amplification = 1.0
    if lower.ndim == 2:
        amplification = std / lower.diagonal()
    check("gain or metric", k - v @ d.T, (bound + abs(v) @ dn)[:, None] * amplification)

    # DK must be an orthogonal projector. Test symmetry directly so
    # large entries of V cannot conceal an oblique left inverse.
    # Use column norms for the SVD error and bound temporary storage
    # for diagonal metrics with many observations and few patterns.
    for start in range(0, n, 128):
        block = slice(start, start + 128)
        skew = d[block] @ k - (d @ k[:, block]).T
        scale = dn @ bound
        if lower.ndim == 2:
            scale = scale * np.maximum(amplification[block, None], amplification)
        check("gain or metric", skew, scale)

    # Change the observation unit by an exact power of two before
    # forming sums, products or energies. Keep exponent headroom for
    # small independent blocks alongside extreme fitted levels.
    white = _whiten(lower, fit.residuals)
    original_y = y
    original_white = white
    x, r, w = fit.parameters, fit.residuals, fit.weighted_residuals
    cost = fit.chi_square
    exponent = int(np.frexp(max(np.max(abs(z)) for z in (y, x, r, w)))[1])
    if abs(exponent) > 450:
        y, x, r, w, white = (
            np.ldexp(z.astype(np.longdouble), -exponent) for z in (y, x, r, w, white)
        )
        cost = np.ldexp(np.longdouble(cost), -2 * exponent)
    # The dense solver can form the weighted residuals from error
    # contrasts before subtracting fitted values. Compare in whitened
    # units at the scale of the operands, including at a perfect fit.
    if lower.ndim == 2 and y.dtype == np.longdouble:
        # LAPACK would narrow a scaled independent block to binary64.
        whitened = y.copy()
        for i in range(n):
            whitened[i] = (y[i] - lower[i, :i] @ whitened[:i]) / lower[i, i]
    else:
        whitened = _whiten(lower, y)
    level = np.hypot.reduce(whitened)
    # Contrast coordinates subtract mode effects from y / std before
    # applying the marginal inverse. Each normalised effect row has
    # unit norm and the mode vector has length sqrt(chi_square).
    # The separate gain product can therefore be tiny even when the
    # operands in the corrected readings are large.
    corrected = np.hypot.reduce(y / std) + np.sqrt(n * cost)
    check("parameters", x - g @ y, abs(g) @ abs(y) + kn * level + marginal * corrected)
    operands = abs(y) + abs(a) @ abs(x)
    # Saved and contrast fits use direct subtraction. The ordinary
    # solver also removes the fitted component of that subtraction.
    raw = y - a @ x
    if not np.array_equal(r, raw):
        refined = _refined_residuals(a, original_y, fit.parameters, g)
        if abs(exponent) > 450:
            refined = np.ldexp(refined.astype(np.longdouble), -exponent)
        if not np.array_equal(r, refined):
            check("residuals", r - raw, operands)
            # Test the current closure independently of the stored cost
            # and weighted residuals. Large estimates cannot set its scale.
            difference = r - refined
            closure = difference - a @ (g @ difference)
            check(
                "residuals",
                closure,
                abs(r) + abs(refined) + abs(a) @ (abs(g) @ abs(difference)),
            )
    # The contrast solver forms x and the weighted residual separately.
    # Propagate the terms in Gy before cancellation, even when both y_i
    # and the corresponding fitted value vanish to working precision.
    operands += abs(a) @ (abs(g) @ abs(y))
    # A zero coefficient in G may itself result from cancellation
    # during orthogonalisation. Include the projections of the input
    # onto each normalised marginal design column before cancellation.
    # Disjoint columns cannot transfer a large independent reading.
    columns = (a / std[:, None]) / design
    projections = abs(columns).T @ abs(y / std)
    operands += abs(a) @ (marginal * projections)
    from_weighted = lower * w if lower.ndim == 1 else lower.T @ w
    # Orthogonal transformations of the independent error modes can
    # mix roundoff across disconnected blocks. Bound this leakage by
    # the length of the mode vector, not the level of the observations.
    mode_length = np.sqrt(cost)
    mode_noise = 64 * n * _EPS * mode_length
    # Forming unit contrasts against y / std also introduces absolute
    # dot-product error, even in disconnected zero blocks. Allow that
    # error up to sqrt(eps) relative to the mode norm. Beyond
    # this the squared error exceeds one ulp of the residual energy.
    # Thus an unrelated fitted level cannot set an arbitrary floor.
    # A parameter supported on just one observation forces the
    # coefficient of that observation in every closure to be zero.
    singleton = np.count_nonzero(a, axis=0) == 1
    active = ~np.any(a[:, singleton], axis=1)
    dot_error = n * _EPS * np.hypot.reduce(y[active] / std[active], initial=0.0)
    projection_error = min(dot_error, np.sqrt(_EPS) * mode_length)
    mode_noise += projection_error
    # At an exact fit the mode vector itself may consist entirely of
    # dot-product error. Only allow this absolute floor when both
    # independently computed residual lengths are at that scale.
    residual_length = np.hypot.reduce(white)
    if lower.ndim == 2 and mode_length:
        # Along the unit mode Lᵀw / ‖Lᵀw‖ the marginal readings have
        # coefficients std * w / ‖Lᵀw‖. Bound their dot product before
        # cancellation, including the whitening of a small eigenmode.
        # Only use this bound when both lengths are unresolved.
        length = np.hypot.reduce(from_weighted)
        if length:
            error = (
                n
                * _EPS
                * (abs(w[active].astype(np.longdouble) / length) @ abs(y[active]))
            )
            if max(mode_length, residual_length) <= error:
                dot_error = max(dot_error, error)
    if max(mode_length, residual_length) <= dot_error:
        mode_noise += dot_error
        # At this resolution the whole mode, not just a fraction
        # of its length, can be dot-product error. The independent
        # wᵀCw identity below still checks the reported cost.
        projection_error = dot_error
    # Compare in observation units, propagating the local products
    # through both triangular factors. A large fitted level in another
    # independent row must not mask an incorrect contrast.
    if lower.ndim == 1:
        check(
            "weighted residuals",
            from_weighted - white,
            operands / lower,
            roundoff=mode_noise,
        )
        energy_scale = white @ white
    else:
        products = abs(lower.T) @ abs(w)
        factors = abs(lower) / std[:, None]
        check(
            "weighted residuals",
            lower @ from_weighted - r,
            operands + abs(lower) @ (products + factors.T @ (operands / std)),
            roundoff=std * mode_noise,
        )
        energy_scale = products @ products
    # The two solvers obtain the cost from whitened residuals or
    # independent modes. In either case it must also equal wᵀCw.
    # Bound cancellation in Lᵀw and perturbations of the correlation
    # matrix independently of the fitted values.
    weighted_energy = from_weighted @ from_weighted
    marginal_weights = std * w
    check(
        "chi_square",
        cost - weighted_energy,
        energy_scale + marginal_weights @ marginal_weights,
    )

    # Project Cw - r onto observable contrasts without constructing
    # the residual matrix. Measure lost precision in the fitted part
    # directly: Gr vanishes in exact arithmetic, as does x - Gy.
    # Large cancelling parameters alone are no evidence of such loss.
    difference = from_weighted - white
    contrast = difference - d @ (k @ difference)
    leakage = np.hypot.reduce(d @ (k @ white)) + np.hypot.reduce(d @ (x - g @ y))
    # The independent solver also forms each contrast as a dot
    # product with y / std. Its rounding error is bounded by n eps
    # times the norm of that input for a unit contrast, including
    # when both projected readings and fitted residuals vanish.
    leakage += dot_error
    scale = np.sqrt(energy_scale) + residual_length
    if lower.ndim == 2:
        scale += np.hypot.reduce(marginal_weights) * max(amplification)
    check("weighted residuals", np.hypot.reduce(contrast), scale, roundoff=leakage)

    energy = white @ white
    # Propagate subtraction error into the squared norm via the sum
    # of the two residuals. Exactly fitted components contribute zero.
    diagonal = lower if lower.ndim == 1 else lower.diagonal()
    noise = (abs(white) + abs(from_weighted)) @ (operands / diagonal)
    check(
        "chi_square",
        cost - energy,
        energy + energy_scale + noise,
        roundoff=(residual_length + mode_length) * projection_error,
    )
    return original_white


def _observable(a, b):
    """Test column-space membership in the supplied coordinates."""
    if a.shape[0] == a.shape[1]:
        return np.zeros(b.shape[1], dtype=bool)

    # A tiny difference of almost equal columns can have large
    # cancelling coefficients. Their scaled length sets the error bound.
    scaled = a / _column_norms(a)
    basis, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    if singular[-1] <= _EPS * len(a) * singular[0]:
        # Eliminate common column parts before orthogonalisation. For
        # Aᵀ = PLU, Uᵀ spans the same space, including tiny independent
        # rows that a normwise SVD of A can lose to rounding.
        _, triangular, rows = lu(scaled.T)
        norms = _column_norms(rows.T)
        basis, singular, right = np.linalg.svd(rows.T / norms, full_matrices=False)
        coordinates = basis.T @ b
        coefficients = right.T @ (coordinates / singular[:, None])
        coefficients = solve_triangular(
            triangular.T, coefficients / norms[:, None], unit_diagonal=True
        )
    else:
        coordinates = basis.T @ b
        coefficients = coordinates / singular[:, None]
    distance = np.hypot.reduce(b - basis @ coordinates, axis=0)
    scale = np.hypot.reduce(b, axis=0) + np.hypot.reduce(coefficients, axis=0)
    return distance > 32 * _EPS * len(a) * scale


def _resolved_closures(a, patterns):
    """Check ambiguous patterns against local, exact row relations."""
    # Eliminate design rows over the binary inputs themselves. Each
    # dependent row gives one closure, with no contribution from unrelated
    # rows. Exact arithmetic avoids leaking a large fitted component into
    # a small closure through a rounded projector.
    pivots = {}
    visible = np.zeros(patterns.shape[1], dtype=bool)
    for i, row in enumerate(a):
        terms = {j: Fraction(float(row[j])) for j in np.flatnonzero(row)}
        weights = {i: Fraction(1)}
        for pivot, (design, relation) in pivots.items():
            if pivot not in terms:
                continue
            ratio = terms[pivot] / design[pivot]
            for target, source in ((terms, design), (weights, relation)):
                for j, value in source.items():
                    target[j] = target.get(j, 0) - ratio * value
                    if not target[j]:
                        del target[j]
        if terms:
            pivot = max(terms, key=lambda j: abs(terms[j]))
            pivots[pivot] = terms, weights
        else:
            for column in np.flatnonzero(~visible):
                products = [
                    weight * Fraction(float(patterns[j, column]))
                    for j, weight in weights.items()
                ]
                # Allow rounding in both the pattern and its fitted
                # counterpart, each at 32 n eps of the local products.
                visible[column] = abs(sum(products)) > Fraction(
                    64 * len(a) * _EPS
                ) * sum(map(abs, products))
            if visible.all():
                break
    return visible


def _thresholds(alpha, power, count):
    critical = float(-ndtri(alpha / (2 * count)))
    if not np.isfinite(critical):
        raise ValueError("Probability too small for this test family")

    def difference(shift):
        return ndtr(-critical - shift) + ndtr(shift - critical) - power

    return critical, brentq(difference, 0, critical + 10)


@np.errstate(over="raise", invalid="raise", divide="raise")
def diagnose_linear(
    design,
    observations,
    covariance,
    patterns=None,
    *,
    targets=None,
    alpha=0.05,
    power=0.8,
    adjustment=None,
    covariance_kind="known",
    test="family",
):
    """Measure signed fault responses and optionally test for observation shifts.

    Parameters
    ----------
    design, observations, covariance : array_like
        Full column rank design A of shape (n, p), values y of shape (n,)
        and positive definite C of shape (n, n) or diagonal vector of
        length n. Supply finite real magnitudes in the units and row
        order of ``adjust_linear``. The fit uses the inverse of C as weight.
    patterns : array_like of shape (n, m), optional
        Columns of signed observation changes per unit fault amplitude.
        Default to one unit shift per original observation.
    targets : array_like of shape (t, p), optional
        Linear functionals of the fitted parameters in target units per
        parameter unit. Default to the parameters themselves.
    alpha, power : float, optional
        False-alarm bound for the declared test and desired detection
        probability for one true shift. Require 0 < alpha < power < 1.
        Defaults are 0.05 and 0.8. Only used for known covariance.
    adjustment : LinearAdjustment, optional
        Unconstrained full-rank fit from ``adjust_linear`` for the same A,
        y and C. Reuse its gain and residuals after checking consistency.
        If omitted, fit once.
    covariance_kind : {'known', 'working'}, optional
        'known' (default) declares Gaussian errors with known absolute
        covariance C in products of observation units. Use 'working' when
        C only specifies fit weights. Then report responses and amplitude
        estimates without standard errors, Gaussian tests or power claims.
    test : {'family', 'single'}, optional
        'family' (default) applies Bonferroni to all m supplied patterns,
        including invisible ones. 'single' requires exactly one pattern
        chosen before inspecting the data and uses alpha without division.

    Returns
    -------
    FaultDiagnostics
        Responses in input order with fixed design, targets and weights.

    Raises
    ------
    TypeError, ValueError
        For invalid arrays, covariance, rank, probabilities, options or
        an incompatible adjustment.
    FloatingPointError
        If the diagnostics cannot be represented in the supplied units.

    Notes
    -----
    A positive amplitude adds the pattern b to y per unit amplitude.
    With gain G and residual map R = I - AG, the residual change is Rb
    and the target change is TGb. A pattern in the column space of A
    leaves no residual even when it moves a target. Test this using the
    distance to the column space after whitening. For shifts within
    round-off there, also check after balancing the design rows so
    a low weight cannot hide a resolvable difference. Scale columns
    by their whitened norms before computing the row lengths.
    With unit-length design columns and least-squares coefficients h,
    the rounding allowance is 32 n times binary64 epsilon times
    (‖b‖ + ‖h‖), allowing for cancellation between columns.
    For ambiguous patterns, also test exact row relations. Allow
    32 n eps for each of the pattern and fitted values, relative to
    the sum of absolute terms in each closure.
    For C = LLᵀ the weighted residual fraction is ‖L⁻¹Rb‖² / ‖L⁻¹b‖².
    With correlated errors this can differ from one minus leverage.

    Apply targets to the exact sum of the initial gain response and
    its residual corrections before rounding the signed shift.

    For a supplied fit, check GA = I and GL = V(L⁻¹A)ᵀ where V is the
    formal parameter covariance. These identities verify the weighted
    least-squares gain together with symmetry of L⁻¹AGL. Check the estimates,
    residuals and cost against y. Compare Cw with the residuals on
    observable contrasts and verify wᵀCw against the reported cost
    for weighted residuals w. Allow 64 n times binary64 epsilon
    scaled by the operands in each identity. At an exact fit, account
    for whitening of rounding errors in the contrast dot product.
    This checks numerical consistency and cannot establish the origin of
    the weights.

    Regress the whitened residual L⁻¹Ry on q = L⁻¹Rb. Under the known
    Gaussian model the score qᵀL⁻¹Ry / ‖q‖ has unit variance because
    whitening makes the residual projection orthogonal [1]_. The standard
    error is 1 / ‖q‖. For k declared tests allocate alpha / (2k) to each
    normal tail by the union bound [2]_. Invert the sum of both shifted
    tail probabilities for power. Collinear residual responses cannot
    distinguish competing explanations. The fit and tests do not select
    observations or estimate weights.

    References
    ----------
    .. [1] Duchnowski, R. and Wyszkowska, P. (2024). Robust procedures in
       processing measurements in geodesy and surveying: a review.
       Measurement Science and Technology 35, 052002, §2, equations 2-4.
       https://doi.org/10.1088/1361-6501/ad28ec
    .. [2] NIST/SEMATECH (2012 update). e-Handbook of Statistical Methods,
       §7.4.7.3, Bonferroni's method, general inequality.
       https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm

    Examples
    --------
    An error common to all heights moves the mean without leaving a residual.

    >>> from thegeodesy.analysis import diagnose_linear
    >>> result = diagnose_linear([[1]]*3, [2, 3, 4], [1]*3, [[1]]*3)
    >>> result.observable.tolist(), result.influence.round(6).tolist()
    ([False], [[1.0]])

    Reuse a synthetic fit of an intercept and a B minus A difference in
    microgals. Test a preselected shift of the first B reading.

    >>> from thegeodesy.analysis import adjust_linear
    >>> a = [[1, 0], [1, 1], [1, 1], [1, 0]]
    >>> y, c = [0, 9, 11, 0], [1]*4
    >>> fit = adjust_linear(a, y, c)
    >>> result = diagnose_linear(a, y, c, [[0], [1], [0], [0]],
    ...                          targets=[[0, 1]], adjustment=fit, test="single")
    >>> result.influence.round(6).tolist(), result.detectable.round(6).tolist()
    ([[0.5]], [3.962035])
    >>> metric = diagnose_linear(a, y, c, adjustment=fit, covariance_kind="working")
    >>> metric.redundancy.round(6).tolist(), metric.critical
    ([0.5, 0.5, 0.5, 0.5], nan)
    """
    if (
        not all(isinstance(v, Real) for v in (alpha, power))
        or not 0 < alpha < power < 1
    ):
        raise ValueError("Require 0 < alpha < power < 1")
    if not isinstance(covariance_kind, str) or covariance_kind not in {
        "known",
        "working",
    }:
        raise ValueError("Expected 'known' or 'working' for covariance_kind")
    if not isinstance(test, str) or test not in ("family", "single"):
        raise ValueError("Expected 'family' or 'single' for test")
    if covariance is None:
        raise ValueError("Supply a known observation covariance or a working metric")

    a, y, c, _ = _inputs(design, observations, covariance, None)
    n, p = a.shape
    b = np.eye(n) if patterns is None else _array(patterns, "patterns", (2,))
    t = np.eye(p) if targets is None else _array(targets, "targets", (2,))
    if b.shape[0] != n or t.shape[1] != p:
        raise ValueError("Check pattern rows and target columns")
    m = b.shape[1]
    if test == "single" and m != 1:
        raise ValueError("A single test requires one prespecified pattern")

    lower = _cholesky(c)
    if adjustment is None:
        fit = adjust_linear(a, y, c)
        white_residuals = _whiten(lower, fit.residuals)
    else:
        fit = adjustment
        white_residuals = _verified_residuals(fit, a, y, lower)

    response = fit.gain @ b
    residual = np.empty_like(b)
    influence = np.empty((len(t), m))
    targets_exact = [
        [(i, Fraction(float(row[i]))) for i in np.flatnonzero(row)] for row in t
    ]
    for j in range(m):
        residual[:, j], terms = _refined_response(a, b[:, j], response[:, j], fit.gain)
        # Round only after cancellation between target components.
        for h, row in enumerate(targets_exact):
            influence[h, j] = float(sum(c * terms[i] for i, c in row))
    # Use the same geometry as the adjustment. A small weighted
    # fraction alone cannot certify invisibility: a low-precision row
    # may carry an independent shift resolved in observation units.
    white_patterns = _whiten(lower, b)
    white_design = _whiten(lower, a)
    # Membership is homogeneous. Leave exponent headroom in both
    # coordinate systems. Exact closures still use the original patterns.
    levels = np.maximum(np.max(abs(b), axis=0), np.max(abs(white_patterns), axis=0))
    shift = np.maximum(np.frexp(levels)[1] - 450, 0)
    visible = _observable(white_design, np.ldexp(white_patterns, -shift))
    if n > p and not visible.all():
        # Equilibrate in observation order. Scaling a reading, its
        # design row and its uncertainty together cancels in this ratio.
        rows = np.hypot.reduce(a / _column_norms(white_design), axis=1)
        rows[rows == 0] = 1
        visible[~visible] = _observable(
            a / rows[:, None],
            np.ldexp(b[:, ~visible], -shift[~visible]) / rows[:, None],
        )
    if n > p and not visible.all():
        visible[~visible] = _resolved_closures(a, b[:, ~visible])
    residual[:, ~visible] = 0
    q = _whiten(lower, residual)
    norm = np.hypot.reduce(q, axis=0)
    visible &= norm > 0
    length = np.hypot.reduce(white_patterns, axis=0)
    redundancy = np.zeros(m)
    redundancy[visible] = (norm[visible] / length[visible]) ** 2

    projection = (q[:, visible] / norm[visible]).T @ white_residuals
    amplitude = np.full(m, np.nan)
    amplitude[visible] = projection / norm[visible]
    se = np.full(m, np.nan)
    score = np.full(m, np.nan)
    detectable = np.where(visible, np.nan, np.inf)
    critical = pvalue = np.nan
    flagged = np.zeros(m, dtype=bool)
    df = fit.degrees_of_freedom
    if covariance_kind == "known":
        critical, threshold = _thresholds(alpha, power, m)
        se[visible] = 1 / norm[visible]
        score[visible] = projection
        detectable[visible] = threshold * se[visible]
        flagged[visible] = abs(projection) > critical
        if df:
            pvalue = float(chi2.sf(fit.chi_square, df))

    return FaultDiagnostics(
        leverage=np.einsum("ij,ji->i", a, fit.gain),
        observable=visible,
        amplitude=amplitude,
        standard_error=se,
        score=score,
        influence=influence,
        detectable=detectable,
        critical=critical,
        flagged=flagged,
        global_pvalue=pvalue,
        residual_response=residual,
        redundancy=redundancy,
        visibility=norm,
        degrees_of_freedom=df,
        covariance_kind=covariance_kind,
        test=test,
    )
