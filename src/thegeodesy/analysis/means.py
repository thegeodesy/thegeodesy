"""Means of a caller-selected group of measurements in one linear unit.

Values and source responses retain the caller's sign. No coordinate or
time conversion is performed. Propagation follows the linear combination
rule of JCGM 100:2008, section 5.2, with fixed weights.
"""

from collections.abc import Mapping, Set
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt

import numpy as np
from pint import Quantity as UnitQuantity
from scipy.sparse import csr_matrix

from thegeodesy.metrology import Quantity, u

from ._linear import _check_values


@dataclass(frozen=True, slots=True)
class MeanResult:
    """Estimate and separate measures of precision.

    Attributes
    ----------
    weights : tuple of float
        Dimensionless coefficients in input order, normalised to sum to one.
    estimate : Quantity
        Scalar mean with the signed input source basis.
    degrees_of_freedom : int
        Number of independent residuals.
    external_uncertainty : pint.Quantity or None
        Standard uncertainty of the mean from scatter in the working
        model, absent without residual degrees of freedom.
    propagated_uncertainty : pint.Quantity or None
        Standard uncertainty from the measurement budget, absent for
        unresolved effects. Both uncertainties use the input unit.
    """

    weights: tuple[float, ...]
    estimate: Quantity
    degrees_of_freedom: int
    external_uncertainty: UnitQuantity | None
    propagated_uncertainty: UnitQuantity | None


def _vector(values):
    if not isinstance(values, Quantity):
        raise TypeError("Supply a measurement Quantity")
    nominal = values.nominal
    if nominal.ndim != 1:
        raise ValueError("Expected a measurement vector")
    if u.Quantity(0, nominal.units).to_base_units().magnitude != 0:
        raise ValueError("Supply a linear unit")
    return nominal.magnitude


def _rounded(value, name):
    """Keep exact zeros distinct from effects below the binary64 range."""
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflow") from exc
    if not isfinite(result):
        raise ValueError(f"{name} overflow")
    if value and not result:
        raise ValueError(f"{name} underflow")
    return result


def _response(matrix, weights):
    """Combine signed CSR entries without rounding individual products."""
    totals = {}
    for i, weight in enumerate(weights):
        start, stop = matrix.indptr[i : i + 2]
        for k in range(start, stop):
            j = matrix.indices[k]
            totals[j] = totals.get(j, 0) + weight * Fraction(matrix.data[k])
    return totals


def _row(totals, width):
    data = [_rounded(value, "Response") for value in totals.values()]
    return csr_matrix((data, list(totals), [0, len(data)]), shape=(1, width))


def _root(variance, name="External uncertainty"):
    """Round the root once, including at the smallest subnormal midpoint."""
    if not variance:
        return 0.0
    exponent = variance.numerator.bit_length() - variance.denominator.bit_length()
    if variance < Fraction(2) ** exponent:
        exponent -= 1
    # Count binary64 steps in the root, then compare its square with
    # the squared midpoint exactly. Ties go to the even significand.
    step = max(exponent // 2 - 52, -1074)
    scaled = variance / Fraction(2) ** (2 * step)
    lower = isqrt(scaled.numerator // scaled.denominator)
    delta = 4 * scaled - (2 * lower + 1) ** 2
    if delta > 0 or (delta == 0 and lower % 2):
        lower += 1
    if not lower:
        if name == "Propagated uncertainty":
            raise ValueError("Response underflow")
        raise ValueError(f"{name} underflow")
    return _rounded(lower * Fraction(2) ** step, name)


def _checked_norm(variance, stored):
    """Compare exact and component-rounded lengths at binary64 precision."""
    norm = _root(variance, "Propagated uncertainty")
    represented = _root(stored, "Propagated uncertainty")
    if abs(Fraction(represented) - Fraction(norm)) * 2**52 > Fraction(norm):
        raise ValueError("Response basis cannot preserve propagated uncertainty")
    return norm


def _check_replay(exact, replay):
    """Opposing gains can preserve unity yet lose a signed effect."""
    if abs(exact - replay) * 2**52 > abs(exact):
        raise ValueError("Rounded weights cannot preserve the fitted effect")


def _result(values, coefficients, dof, *, scatter=None):
    nominal = values.nominal
    total = sum(coefficients)
    weights = [w / total for w in coefficients]
    reported = tuple(_rounded(w, "Weight") for w in weights)
    # Sum the stored coefficients exactly, even for opposing large gains.
    # Allow one spacing at unity, independent of the sizes of the weights.
    rounded = list(map(Fraction, reported))
    if abs(sum(rounded) - 1) > Fraction(1, 2**52):
        raise ValueError("Rounded weights cannot preserve unit gain")
    readings = list(map(Fraction, nominal.magnitude.tolist()))
    level = sum(w * y for w, y in zip(weights, readings, strict=True))
    level_float = _rounded(level, "Estimate")
    if dof and scatter is None:
        variance = (
            sum(w * (y - level) ** 2 for w, y in zip(weights, readings, strict=True))
            / dof
        )
        scatter = _root(variance)

    responses = values.responses
    totals = {
        source: _response(matrix, weights) for source, matrix in responses.items()
    }
    if min(weights) < 0 and weights != rounded:
        # Separate unit gain from the signed effect of the contrasts.
        # Centre at the midrange so a translated datum cannot change
        # either the replay error or its scale, even across zero.
        low, high = min(readings), max(readings)
        centre = (low + high) / 2
        replay = sum(w * (y - centre) for w, y in zip(rounded, readings, strict=True))
        shift = level - centre
        scale = max(high - centre, abs(shift))
        if abs(replay - shift) * 2**52 > scale:
            raise ValueError("Rounded weights cannot preserve the fitted effect")
        for source, matrix in responses.items():
            replay = _response(matrix, rounded)
            for column, value in totals[source].items():
                _check_replay(value, replay[column])

    effects = {}
    known = stored_known = 0
    resolved = True
    for source, row in totals.items():
        effect = _row(row, responses[source].shape[1])
        effects[source] = effect
        variance = sum(v * v for v in row.values())
        stored = sum(Fraction(v) ** 2 for v in effect.data)
        # An unresolved derivative still has a signed basis to preserve.
        # Its length is not a contribution to the known variance.
        _checked_norm(variance, stored)
        if source.known:
            known += variance
            stored_known += stored
        elif variance:
            resolved = False

    norm = _checked_norm(known, stored_known)
    estimate = Quantity.from_responses(u.Quantity(level_float, nominal.units), effects)
    propagated = u.Quantity(norm, nominal.units) if resolved else None
    external = u.Quantity(scatter, nominal.units) if dof else None
    return MeanResult(
        reported,
        estimate,
        dof,
        external,
        propagated,
    )


def equal_weight_mean(values: Quantity) -> MeanResult:
    """Give each observation the same weight.

    Parameters
    ----------
    values : Quantity
        Non-empty vector in one linear unit. Unknown errors are allowed.

    Returns
    -------
    MeanResult
        Arithmetic mean. External uncertainty is the sample standard
        deviation divided by the square root of the sample size.

    Raises
    ------
    TypeError, ValueError
        For an invalid measurement vector.
        ValueError also indicates overflow or rounding a nonzero estimate,
        weight, response component or uncertainty to zero, or loss of unit
        gain by more than one floating-point spacing at one. A response
        basis must preserve each source length and the combined known
        uncertainty within binary64 precision or ValueError is raised.

    Examples
    --------
    >>> from thegeodesy.analysis.means import equal_weight_mean
    >>> from thegeodesy.metrology import Quantity
    >>> float(equal_weight_mean(Quantity([0, 10])).estimate.nominal.magnitude)
    5.0
    """
    n = _vector(values).size
    return _result(values, [Fraction(1)] * n, n - 1)


def _scale_ratio(value):
    """Convert one scale without promoting it with its neighbours."""
    _check_values(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(int(value))
    scalar = np.asarray(value)
    if scalar.dtype.kind not in "fiu":
        raise TypeError("Expected real numerical standard uncertainties")
    if scalar.ndim or not np.isfinite(scalar):
        raise ValueError("Expected a finite scalar standard uncertainty")
    if scalar.dtype.kind in "iu":
        return Fraction(int(scalar))
    return Fraction(*scalar[()].as_integer_ratio())


def inverse_variance_mean(values: Quantity, standard_uncertainties) -> MeanResult:
    """Weight readings by the reciprocal variances of independent errors.

    Parameters
    ----------
    values : Quantity
        Non-empty vector in one linear unit. Include all sources here
        for propagation, including any common calibration.
    standard_uncertainties : array_like
        One finite positive number per reading in the displayed unit.
        These independent scales determine weights only. An exact reading
        requires a different model. The calculation uses the input scales
        as exact ratios of the supplied integers or floating-point values.
        Supply an ordered sequence or one-dimensional real numeric array
        without masks or units. Weights are rounded only for reporting.

    Returns
    -------
    MeanResult
        External variance is the sum of normalised weighted squared
        residuals divided by n - 1, when n exceeds one.

    Raises
    ------
    TypeError, ValueError
        For invalid measurements, missing or invalid scales or weights
        too small to represent.
        ValueError also indicates overflow or rounding a nonzero estimate,
        weight, response component or uncertainty to zero, or loss of unit
        gain by more than one floating-point spacing at one. A response
        basis must preserve each source length and the combined known
        uncertainty within binary64 precision or ValueError is raised.

    Examples
    --------
    >>> from thegeodesy.analysis.means import inverse_variance_mean
    >>> from thegeodesy.metrology import Quantity
    >>> x = Quantity([0, 10], uncertainty=[1, 2])
    >>> inverse_variance_mean(x, [1, 2]).weights
    (0.8, 0.2)
    """
    n = _vector(values).size
    scales = standard_uncertainties
    if isinstance(scales, np.ndarray):
        _check_values(scales)
        if scales.dtype.kind not in "fiu":
            raise TypeError("Expected real numerical standard uncertainties")
        if scales.ndim != 1:
            raise ValueError("Expected a vector of standard uncertainties")
    else:
        # Even a range spanning the signed integer boundary can promote
        # to float64 if converted as a whole. Inspect original entries.
        if (
            isinstance(scales, (str, bytes, Mapping, Set))
            or not hasattr(scales, "__getitem__")
            or hasattr(scales, "units")
            or hasattr(scales, "unit")
        ):
            raise TypeError("Expected an ordered sequence of numerical scales")
        mask = getattr(scales, "mask", None)
        if not callable(mask) and mask is not None and np.any(mask):
            raise ValueError("Expected unmasked standard uncertainties")
    ratios = [_scale_ratio(scale) for scale in scales]
    if len(ratios) != n or any(scale <= 0 for scale in ratios):
        raise ValueError("Supply one positive standard uncertainty per reading")
    weights = [scale**-2 for scale in ratios]
    return _result(values, weights, n - 1)


def covariance_mean(values: Quantity) -> MeanResult:
    """Fit a common level using the complete measurement covariance.

    Parameters
    ----------
    values : Quantity
        Non-empty vector in one linear unit with a known error budget.

    Returns
    -------
    MeanResult
        Least-squares mean with possibly negative weights. External
        uncertainty scales the fitted standard uncertainty by the square
        root of reduced chi-square. Propagation retains the original scale.
        Redundant observations share the minimum-norm weights. Exact
        dependencies are checked against the stored binary responses.
        The rank counts independent contrasts in that basis, even when
        their variances lie outside the floating-point range.

    Raises
    ------
    TypeError, ValueError
        For invalid measurements, unknown errors or inconsistent exact
        relations. Null covariance directions impose exact equations.
        ValueError also indicates overflow or rounding a nonzero estimate,
        weight, response component or uncertainty to zero, or loss of unit
        gain by more than one floating-point spacing at one. A response
        basis must preserve each source length and the combined known
        uncertainty within binary64 precision or ValueError is raised.
        Opposing rounded weights must preserve each signed response
        within binary64 relative precision, including exact zeros.
        For readings centred at the midrange, the replay error must
        not exceed one binary64 epsilon times the larger of the
        half-range and the absolute centred estimate.

    Notes
    -----
    For a symmetric covariance matrix, identical rows retain identical
    source responses. Other exact dependencies can be perturbed during
    numerical factorisation. The fit uses the stored responses, so even
    a small difference can introduce a contrast and large opposing
    weights. Pass the signed basis via Quantity.from_responses when
    exact linear relations between sources are known.

    Examples
    --------
    >>> from thegeodesy.analysis.means import covariance_mean
    >>> from thegeodesy.metrology import Quantity
    >>> x = Quantity([0, 10], covariance=[[1, 2], [2, 5]])
    >>> round(float(covariance_mean(x).estimate.nominal.magnitude), 6)
    -5.0
    """
    x = _vector(values)
    if missing := values.uncertainty.missing:
        raise ValueError(f"Unknown covariance from {missing[0]}")

    # A floating-point solver covariance can lose independent directions
    # even after rescaling if the sources span widely different scales.
    # Accumulate each independent source direction before rounding any
    # covariance products. A rounded gain can destroy an exact cancellation.
    n = x.size
    gram = np.full((n, n), Fraction(0), dtype=object)
    for matrix in values.responses.values():
        columns = matrix.tocsc()
        for start, stop in zip(columns.indptr[:-1], columns.indptr[1:], strict=True):
            rows = columns.indices[start:stop]
            direction = list(map(Fraction, columns.data[start:stop]))
            gram[np.ix_(rows, rows)] += np.outer(direction, direction)

    diagonal = gram.diagonal()
    if all(diagonal) and np.count_nonzero(gram) == n:
        weights = [1 / v for v in diagonal]
        return _result(values, weights, n - 1)

    readings = np.array(list(map(Fraction, x.tolist())))
    basis = np.eye(n, dtype=int) * Fraction(1)
    weights = basis[0].copy()
    chi_square = Fraction(0)
    # Orthogonalise successive differences from the first reading.
    # Every update has zero coefficient sum, preserving unit gain.
    contrasts = basis[1:] - weights
    dependencies = []
    for i, contrast in enumerate(contrasts):
        response = gram @ contrast
        variance = contrast @ response
        residual = contrast @ readings
        if not variance:
            if residual:
                raise ValueError("Inconsistent exact observation relation")
            # This contrast changes neither level nor response. Keep an
            # orthogonal basis for all such changes of weights.
            direction = contrast.copy()
            for v in dependencies:
                direction -= (direction @ v / (v @ v)) * v
            dependencies.append(direction)
            continue
        chi_square += residual**2 / variance
        weights -= (weights @ response / variance) * contrast
        remaining = contrasts[i + 1 :]
        remaining -= np.outer(remaining @ response / variance, contrast)

    # Each nonzero contrast contributes one independent residual.
    dof = n - 1 - len(dependencies)
    scatter = None
    if dof:
        scatter = _root((weights @ gram @ weights) * chi_square / dof)

    # The minimum-norm gain is perpendicular to every redundant contrast.
    for v in dependencies:
        weights -= (weights @ v / (v @ v)) * v
    return _result(values, weights, dof, scatter=scatter)
