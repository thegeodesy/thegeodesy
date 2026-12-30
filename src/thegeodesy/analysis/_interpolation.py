"""Piecewise linear interpolation of measurements at fixed epochs."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from thegeodesy.metrology import Quantity


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementInterpolation:
    """Interpolated measurements and their weights in target order.

    Attributes
    ----------
    values : thegeodesy.metrology.Quantity
        Length-m vector in the sample unit, retaining signed source responses.
    matrix : scipy.sparse.csr_matrix of shape (m, n)
        Dimensionless map from n samples to m targets. Each row contains
        one entry for an exact match or two for an interior target.
    left, right : ndarray of int, shape (m,)
        Zero-based indices of the bracketing samples in input order.
        Both indices identify the same sample at a knot.
    right_fraction : ndarray of float, shape (m,)
        Fraction of the interval elapsed towards the right sample.
        This is zero at a knot, where the left weight is one. Use the
        matrix for both weights, as the right fraction can round to one
        just before a knot.
    gap_ns : ndarray of int64, shape (m,)
        Elapsed SI nanoseconds between bracketing samples, zero at a knot.
    """

    values: "Quantity"
    matrix: csr_matrix
    left: np.ndarray
    right: np.ndarray
    right_fraction: np.ndarray
    gap_ns: np.ndarray


def _definition_scale(factors):
    """Combine the defining ratios, including those of derived units."""
    from pint.util import ParserHelper

    from thegeodesy.metrology import u

    scale = Fraction(1)
    for name, power in factors:
        if int(power) != power:
            return None
        canonical = u.get_name(name)
        if not canonical:
            continue
        definition = u._units[canonical]
        if definition.is_base:
            continue
        # Root-unit factors have already rounded products such as
        # (1/10)**3 for a litre. Read the shared definition and let
        # Pint parse its scale as a ratio, including divisions such
        # as a foot defined as a third of a yard.
        raw = getattr(definition, "raw", "")
        if not raw and canonical.startswith("delta_"):
            # Pint generates differences from affine units. Use the
            # defining slope (e.g. 5/9 for °F) without the point offset.
            point = u._units.get(canonical.removeprefix("delta_"))
            raw = getattr(point, "raw", "")
        if raw:
            expression = raw.split("=")[1].split(";")[0].strip()
            factor = ParserHelper.from_string(expression, non_int_type=Fraction).scale
        else:
            # Pint generates prefixed units on demand. SI prefix
            # factors are decimal powers and binary prefixes are integers.
            factor = Fraction(str(definition.converter.scale))
        reference = _definition_scale(definition.reference.items())
        if reference is None:
            return None
        scale *= (factor * reference) ** int(power)
    return scale


def _seconds_per_unit(unit):
    """Allow a duration only, excluding units such as seconds per degree."""
    from thegeodesy.metrology import magnitude_in, u

    # Check the complete duration with the shared registry. A previously
    # rounded compound scale such as 1/nHz can be hundreds of ticks off.
    seconds = magnitude_in(1 * unit, u.s)
    if (1 * unit).to_base_units().units != u.s:
        raise ValueError("Supply max_gap as a duration without angular factors")
    scale = _definition_scale((1 * unit).to_tuple()[1])
    # Fractional powers can give irrational unit scales.
    return Fraction(str(float(seconds))) if scale is None else scale


def _gap_limit_ns(max_gap):
    from thegeodesy.metrology import u

    if not isinstance(max_gap, u.Quantity) or max_gap.ndim != 0:
        raise TypeError("Supply a scalar max_gap with time units")
    value = max_gap.magnitude.item()
    if np.ma.is_masked(max_gap.magnitude) or isinstance(value, bool | np.bool_):
        raise ValueError("Expected a real, unmasked max_gap")

    # An integer picosecond count can exceed uint64 before scaling.
    if isinstance(value, Integral):
        magnitude = int(value)
    elif isinstance(value, float | np.floating) and np.isfinite(value):
        magnitude = Fraction(*value.as_integer_ratio())
    else:
        raise ValueError("Expected a finite, real max_gap")
    limit = round(magnitude * _seconds_per_unit(max_gap.units) * 10**9)
    if not 1 <= limit <= np.iinfo(np.int64).max:
        raise ValueError("Expected a positive max_gap in the signed nanosecond range")
    return limit


def _weight(distance, gap, *, at_knot):
    """Round the ratio of integer ticks only after division."""
    weight = np.full(gap.size, at_knot)
    wide = gap > 2**53
    np.divide(distance, gap, out=weight, where=(gap != 0) & ~wide)
    if np.any(wide):
        # Python integer division avoids rounding the numerator and
        # denominator separately, which can spoil unit gain on a common source.
        weight[wide] = np.divide(distance[wide], gap[wide], dtype=object)
    return weight


def _refine(estimate, first, last, elapsed, gap):
    """Round the interpolant once, even when the products cancel."""
    equal = first == last
    estimate[equal] = first[equal]

    # A signed unit vector already gives the correctly rounded weight.
    # Other entries need the integer time distances and the exact ratios
    # of the two binary64 inputs. Python integers cannot wrap here.
    unit = ((abs(first) == 1) & (last == 0)) | ((first == 0) & (abs(last) == 1))
    for i in np.flatnonzero(~(equal | unit)):
        t, span = int(elapsed[i]), int(gap[i])
        a, p = first[i].as_integer_ratio()
        b, q = last[i].as_integer_ratio()
        numerator = (span - t) * a * q + t * b * p
        estimate[i] = numerator / (span * p * q)
        if numerator and estimate[i] == 0:
            raise FloatingPointError("Nonzero interpolated value rounds to zero")


def _estimate(nominal, matrix, left, right, elapsed, gap):
    from thegeodesy.metrology import u

    samples = np.asarray(nominal.magnitude, dtype=float)
    estimate = matrix @ samples
    _refine(estimate, samples[left], samples[right], elapsed, gap)
    return u.Quantity(estimate, nominal.units)


def _refine_responses(values, result, left, right, elapsed, gap):
    """Include every active source direction, even if propagation gave zero."""
    from thegeodesy.metrology import Quantity

    effects = result.responses
    if not effects:
        return result

    for source, samples in values.responses.items():
        # Use the union of the endpoint patterns. A missing entry in the
        # sparse product may be a genuine cancellation or a rounded one.
        start, stop = samples[left], samples[right]
        rows, cols = (start.astype(bool) + stop.astype(bool)).nonzero()
        if not rows.size:
            continue
        first = np.asarray(start[rows, cols]).ravel()
        last = np.asarray(stop[rows, cols]).ravel()
        data = np.asarray(effects[source][rows, cols]).ravel()
        _refine(data, first, last, elapsed[rows], gap[rows])
        refined = csr_matrix((data, (rows, cols)), shape=start.shape)
        refined.eliminate_zeros()
        effects[source] = refined

    return Quantity.from_responses(result.nominal, effects)


def _display(result, unit, nominal=None):
    """Convert without silently losing a value or source direction."""
    from thegeodesy.metrology import u

    if result.original_unit == unit:
        return result
    converted = result.to(unit)

    # A finite reading can round to the origin of an affine scale.
    # Only multiplicative conversions preserve zero in both directions.
    if u.Quantity(0.0, result.original_unit).m_as(unit) == 0 and np.any(
        (converted.nominal.magnitude == 0) & (result.nominal.magnitude != 0)
    ):
        raise FloatingPointError("Nonzero interpolated value rounds to zero")

    # A change of unit only scales each column. Even a single lost entry
    # can incorrectly make the uncertainty of one target appear complete.
    displayed = converted.responses
    for source, matrix in result.responses.items():
        if matrix.count_nonzero() != displayed[source].count_nonzero():
            raise FloatingPointError("Nonzero interpolated response rounds to zero")
    if nominal is not None and not np.array_equal(
        nominal.magnitude, converted.nominal.magnitude
    ):
        return converted._with_displayed_nominal(nominal)
    return converted


def interpolate_measurements(source, values, target, *, max_gap):
    r"""Interpolate timed measurements linearly and propagate their uncertainty.

    Parameters
    ----------
    source : thegeodesy.referencing.Epoch
        Nonempty vector of n sample epochs in strictly increasing order
        at nanosecond resolution. One sample permits exact matches only.
    values : thegeodesy.metrology.Quantity or pint.Quantity
        Vector of n finite measurements in sample order. Pint values
        are exact. Use a measurement Quantity for uncertain samples.
    target : thegeodesy.referencing.Epoch
        Nonempty vector of m epochs within the sample span. Repetitions
        and any order are allowed. Either vector may use UTC, TAI or TT.
    max_gap : pint.Quantity
        Inclusive upper bound on the interval between bracketing samples.
        Supply a positive finite scalar duration that rounds to at least
        one nanosecond and fits a signed 64-bit nanosecond count.

    Returns
    -------
    MeasurementInterpolation
        Values in the supplied unit, sparse interpolation matrix, bracket
        indices, right fractions and gaps in nanoseconds, all in target order.

    Raises
    ------
    TypeError
        For unsupported epochs or measurements, or a gap limit without
        units or with a nonscalar magnitude.
    ValueError
        For invalid shapes, measurements or gap limits, unordered or
        duplicate knots, extrapolation or a gap exceeding ``max_gap``.
    OverflowError
        If an elapsed time exceeds the signed 64-bit nanosecond range.
    FloatingPointError
        If a nonzero interpolated value or response rounds to zero.

    Notes
    -----
    Measure elapsed SI time from the first sample in TAI to account for
    UTC leap seconds [1]_. Round elapsed times and the gap limit to the
    nearest nanosecond, with ties to even. For the gap limit, combine the
    supplied magnitude with the defining ratios of the units before rounding.
    For fractional powers, use the registry's combined conversion factor.
    At a knot, select that sample alone regardless of neighbouring gaps.

    For a target :math:`t` between :math:`a` and :math:`b`, the two
    linear basis functions [2]_ give weights :math:`(b-t)/(b-a)` and
    :math:`(t-a)/(b-a)`. The resulting matrix :math:`W` is also the
    Jacobian with respect to the samples. Applying it to each signed
    response gives covariance :math:`W C W^{\mathsf{T}}` for sample
    covariance :math:`C` [3]_ without forming either covariance matrix.

    A request consisting entirely of knots selects the stored measurements
    in target order, retaining their original precision. For interpolation,
    combine signed responses in the original unit before scaling. Where a
    lower-precision or affine display conversion has already rounded
    the nominal samples, interpolate those displayed values. Keep the
    display estimate separately from the original response basis.
    Converting it to the original unit can lose nominal precision.

    Interpolation uses binary64. Integers of magnitude above :math:`2^{53}`
    can round on conversion. At knots and between identical endpoints,
    copy the binary64 value exactly before any unit conversion. Otherwise,
    round each interpolated value and response once using integer time
    distances. A product with the returned matrix can differ because its
    weights are already rounded. Later differences use stored responses,
    so distinct responses rounding to the same value are indistinguishable.
    Timing uncertainty and interpolation model error are excluded.

    References
    ----------
    .. [1] IAU SOFA Board (2023). SOFA Time Scale and Calendar Tools,
       C edition, revision 1.63, section 3.5.1.
       https://www.iausofa.org/s/sofa_ts_c.pdf
    .. [2] Temme, N. M. (2026). Numerical Methods. NIST Digital Library
       of Mathematical Functions, version 1.2.9, section 3.3(i),
       equations (3.3.1)-(3.3.2) with n = 1. https://dlmf.nist.gov/3.3.i
    .. [3] JCGM (2011). Evaluation of measurement data, Supplement 2 to
       the GUM, JCGM 102:2011, section 6.2.1.3, equation (3).
       https://www.bipm.org/documents/20126/2071204/JCGM_102_2011_E.pdf#page=23

    Examples
    --------
    Interpolate synthetic displacements halfway between successive samples.
    The shared middle sample contributes to both estimates.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import interpolate_measurements
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.referencing import Epoch, Interval
    >>> t = Epoch(2451545, scale="tai") + Interval(np.arange(5) * 10**9)
    >>> x = Quantity([0, 4, 6] * u.mm, uncertainty=1)
    >>> result = interpolate_measurements(t[::2], x, t[1::2], max_gap=2 * u.s)
    >>> result.values.nominal.m_as(u.mm).tolist()
    [2.0, 5.0]
    >>> result.matrix.toarray().tolist()
    [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]
    >>> result.values[0].covariance(result.values[1]).m_as(u.mm**2).item()
    0.25
    """
    # Metrology imports the underlying analysis routines.
    from thegeodesy.metrology import Quantity, propagate, u
    from thegeodesy.referencing import Epoch

    for name, epochs in (("source", source), ("target", target)):
        if not isinstance(epochs, Epoch):
            raise TypeError(f"Expected {name} epochs as an Epoch")
        if len(epochs.shape) != 1 or not epochs.shape[0]:
            raise ValueError(f"Expected a nonempty vector of {name} epochs")
    if isinstance(values, u.Quantity):
        values = Quantity.exact(values)
    if not isinstance(values, Quantity):
        raise TypeError("Supply measurements as a Quantity or with physical units")
    nominal = values.nominal
    if nominal.shape != source.shape:
        raise ValueError("Supply one measurement per source epoch")
    limit = _gap_limit_ns(max_gap)

    tai = source.to_scale("tai")
    origin = tai[0]
    knots = (tai - origin).nanoseconds
    times = (target.to_scale("tai") - origin).nanoseconds
    if np.any(knots[1:] <= knots[:-1]):
        raise ValueError(
            "Source epochs must increase strictly at nanosecond resolution"
        )
    if np.any((times < 0) | (times > knots[-1])):
        raise ValueError("Source epochs must bracket all target epochs")

    right = np.searchsorted(knots, times)
    interior = knots[right] != times
    left = right - interior
    gap = knots[right] - knots[left]
    if np.any(gap > limit):
        raise ValueError("Interpolation interval exceeds max_gap")

    # Subtract integer ticks before division. Near the right knot, forming
    # the left weight as one minus the right fraction can lose a source.
    left_weight = _weight(knots[right] - times, gap, at_knot=1.0)
    elapsed = times - knots[left]
    fraction = _weight(elapsed, gap, at_knot=0.0)
    rows = np.arange(times.size)
    matrix = csr_matrix(
        (
            np.r_[left_weight, fraction[interior]],
            (np.r_[rows, rows[interior]], np.r_[left, right[interior]]),
        ),
        shape=(times.size, knots.size),
    )

    basis = values.to(values.original_unit)
    if not np.any(interior):
        # Selection preserves the original signed responses and nominal
        # precision, even after a lower-precision unit conversion.
        selected = _display(basis[left], nominal.units, nominal[left])
        return MeasurementInterpolation(selected, matrix, left, right, fraction, gap)

    original = nominal if basis is values else basis.nominal
    estimate = _estimate(original, matrix, left, right, elapsed, gap)
    result = propagate(estimate, (basis, matrix))
    result = _refine_responses(basis, result, left, right, elapsed, gap)

    displayed = None
    if basis is not values and (
        nominal.dtype.itemsize < np.dtype(float).itemsize
        or nominal.units.is_compatible_with(u.K)
        or not np.array_equal(basis.nominal.m_as(nominal.units), nominal.magnitude)
    ):
        # Repeating a narrow conversion in binary64 can move a knot.
        # A round trip via kelvin can also erase a small Celsius result.
        displayed = _estimate(nominal, matrix, left, right, elapsed, gap)
    converted = _display(result, nominal.units, displayed)
    return MeasurementInterpolation(converted, matrix, left, right, fraction, gap)
