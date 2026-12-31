"""Within-segment statistics of finite real scalar magnitudes.

Use one linear unit and sign convention throughout, with elapsed SI seconds
on a continuous scale. No frame or epoch is assumed. Supply unmasked data
and split runs explicitly at resets. No filtering or noise fitting is done.
"""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import isclose, isfinite, ldexp, sqrt
from numbers import Integral, Real
from typing import NamedTuple


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError("Expected a real magnitude")
    if not isfinite(x):
        raise ValueError("Expected a finite magnitude")
    return float(x)


def _row(row):
    if row is None:
        return None
    if not isinstance(row, Mapping):
        raise TypeError("Expected a source mapping or None")
    return {key: _number(x) for key, x in row.items()}


@dataclass(frozen=True)
class Segment:
    """Define one uninterrupted sequence in acquisition order.

    Parameters
    ----------
    seconds : sequence of float
        Nonempty strictly increasing elapsed seconds from a local origin.
    values : sequence of float
        One signed reading per time, in a common unit.
    responses : sequence of mappings or None, optional
        Map independent unit-variance source identifiers to signed changes
        in reading units per positive standard perturbation. Equal keys
        denote the same source. An empty mapping means exact. None for
        a row or the whole sequence means unknown.

    Raises
    ------
    TypeError, ValueError
        For invalid numbers, lengths, time order or source mappings.
    """

    seconds: tuple
    values: tuple
    responses: tuple | None = None

    def __post_init__(self):
        times = tuple(map(_number, self.seconds))
        values = tuple(map(_number, self.values))
        rows = (
            (None,) * len(times)
            if self.responses is None
            else tuple(map(_row, self.responses))
        )
        if not times or len(times) != len(values) or len(times) != len(rows):
            raise ValueError("Expected matching nonempty sequences")
        if any(b <= a for a, b in pairwise(times)):
            raise ValueError("Times must increase within a segment")
        object.__setattr__(self, "seconds", times)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "responses", rows)


class Scatter(NamedTuple):
    """Reading count, degrees of freedom and variances in squared units."""

    count: int
    dof: int
    observed: float | None
    predicted: float | None
    excess: float | None


# Express binary64 readings in multiples of the smallest subnormal.
# Integer differences, products and rolling sums then share exact scales.
_UNIT = 1 << 1074
_SQUARE = _UNIT * _UNIT


def _scaled(x):
    numerator, denominator = x.as_integer_ratio()
    return numerator * (_UNIT // denominator)


def _root_ratio(numerator, denominator):
    # Remove an even power of two before converting the ratio to float.
    if not numerator:
        return 0.0
    exponent = (numerator.bit_length() - denominator.bit_length()) // 2
    if exponent >= 0:
        ratio = numerator / (denominator << (2 * exponent))
    else:
        ratio = (numerator << (-2 * exponent)) / denominator
    return ldexp(sqrt(ratio), exponent)


def _sum_squares(column, n):
    # Exact centring includes implicit zeros in the full column length n.
    total = squares = 0
    for value in column:
        x = _scaled(value)
        total += x
        squares += x * x
    return Fraction(n * squares - total * total, n)


def _estimate(count, dof, observed, predicted, factor=1):
    if not dof:
        return Scatter(count, dof, None, None, None)
    divisor = factor * dof * _SQUARE
    obs = float(observed / divisor)
    if predicted is None:
        return Scatter(count, dof, obs, None, None)
    pred = float(predicted / divisor)
    return Scatter(count, dof, obs, pred, float((observed - predicted) / divisor))


def pooled_scatter(segments):
    """Pool sample variances after removing a separate mean per segment.

    Parameters
    ----------
    segments : iterable of Segment
        Runs of readings of the same observable.

    Returns
    -------
    Scatter
        Reading count, sum of n - 1 over runs, observed and predicted
        variances and their signed difference. Divide both centred sums
        of squares by the pooled degrees of freedom. Prediction sums over
        source columns. Zero degrees of freedom gives unavailable (None)
        variances. Unknown contributing responses withhold prediction
        and excess only.

    Examples
    --------
    >>> pooled_scatter([Segment([0, 1], [1, 3], [{'z': 4}, {'z': 4}])])
    Scatter(count=2, dof=1, observed=2.0, predicted=0.0, excess=2.0)
    """
    count = dof = 0
    observed = predicted = 0
    for run in segments:
        n = len(run.values)
        count += n
        dof += n - 1
        if n == 1:
            continue
        observed += _sum_squares(run.values, n)
        if predicted is None or None in run.responses:
            predicted = None
            continue
        columns = defaultdict(list)
        for row in run.responses:
            for key, x in row.items():
                columns[key].append(x)
        predicted += sum(_sum_squares(col, n) for col in columns.values())
    return _estimate(count, dof, observed, predicted)


class LagBin(NamedTuple):
    """Bin limits in seconds, pair statistics and dimensionless correlations."""

    lower: float
    upper: float
    pairs: int
    observed: float | None
    predicted: float | None
    excess: float | None
    symmetric: float | None
    cosine: float | None


@dataclass
class _Totals:
    pairs: int = 0
    observed: int = 0
    predicted: int | None = 0
    aa: int = 0
    ab: int = 0
    bb: int = 0

    def add(self, a, b, left, right):
        self.pairs += 1
        a, b = _scaled(a), _scaled(b)
        self.observed += (b - a) ** 2
        self.aa += a * a
        self.ab += a * b
        self.bb += b * b
        if left is None or right is None:
            self.predicted = None
        elif self.predicted is not None:
            for key in left.keys() | right.keys():
                delta = _scaled(right.get(key, 0)) - _scaled(left.get(key, 0))
                self.predicted += delta * delta

    def result(self, lo, hi):
        n = self.pairs
        stats = _estimate(n, n, self.observed, self.predicted, factor=2)
        total = self.aa + self.bb
        cosine = None
        if self.aa and self.bb:
            magnitude = _root_ratio(self.ab**2, self.aa * self.bb)
            cosine = -magnitude if self.ab < 0 else magnitude
        return LagBin(
            lo,
            hi,
            n,
            stats.observed,
            stats.predicted,
            stats.excess,
            2 * self.ab / total if total else None,
            cosine,
        )


def lagged_pairs(segments, edges):
    """Bin within-run pairs by later minus earlier elapsed time.

    Parameters
    ----------
    segments : iterable of Segment
        Supply residuals if centred correlations are wanted.
    edges : sequence of float
        At least two strictly increasing nonnegative limits in seconds.

    Returns
    -------
    tuple of LagBin
        One result per half-open interval [lower, upper). Each pair
        contributes half the squared difference and half the squared
        norm of the response difference. Return their means in squared
        units and observed minus predicted. Unknown responses withhold
        prediction and excess for the affected bin. For earlier a and
        later b, symmetric is 2 sum(ab) / sum(a² + b²) and cosine is
        sum(ab) / (norm(a) norm(b)), without centring. Empty estimates
        and ratios with zero denominator are None.

    Raises
    ------
    TypeError, ValueError
        For invalid edges.

    Examples
    --------
    >>> bins = lagged_pairs([Segment([0, 1, 3], [0, 2, 5])], [1, 3, 4])
    >>> [(x.pairs, x.observed) for x in bins]
    [(2, 3.25), (1, 12.5)]
    """
    limits = tuple(map(_number, edges))
    if len(limits) < 2 or limits[0] < 0 or any(b <= a for a, b in pairwise(limits)):
        raise ValueError("Expected increasing nonnegative lag edges")
    bins = [_Totals() for _ in limits[1:]]
    for run in segments:
        times = run.seconds
        for i, t in enumerate(times):
            for j in range(i + 1, len(times)):
                lag = times[j] - t
                if lag >= limits[-1]:
                    break
                k = bisect_right(limits, lag) - 1
                if k >= 0:
                    bins[k].add(
                        run.values[i], run.values[j], run.responses[i], run.responses[j]
                    )
    return tuple(acc.result(limits[i], limits[i + 1]) for i, acc in enumerate(bins))


class AllanDeviation(NamedTuple):
    """Averaging time in seconds, difference count and deviation in input units."""

    seconds: float
    count: int
    deviation: float | None


def overlapping_allan_deviation(segments, cadence, samples):
    """Compute overlapping Allan deviation of regular rate-like samples.

    Parameters
    ----------
    segments : iterable of Segment
        Split at missing samples. Each run must follow the supplied grid
        within 1e-12 of the cadence per step. Responses are unused.
    cadence : float
        Positive sampling interval in seconds.
    samples : int
        Positive number of samples per average.

    Returns
    -------
    AllanDeviation
        Square root of half the mean squared difference of adjacent
        non-overlapping block means, advancing one sample per start.
        Pool all starts across runs. Return None for no complete pair.

    Raises
    ------
    TypeError, ValueError
        For invalid cadence, sample count or unequal spacing.

    References
    ----------
    W. J. Riley (2008), Handbook of Frequency Stability Analysis,
    NIST Special Publication 1065, July 2008, section 5.2.4,
    Overlapping Allan Variance. Take the square root of equation (10)
    for frequency data.

    Examples
    --------
    >>> overlapping_allan_deviation([Segment([0, 2], [1, 1])], 2, 1)
    AllanDeviation(seconds=2.0, count=1, deviation=0.0)
    """
    step = _number(cadence)
    if (
        isinstance(samples, bool)
        or not isinstance(samples, Integral)
        or samples < 1
        or step <= 0
    ):
        raise ValueError("Expected positive cadence and integer sample count")
    m = int(samples)
    count = 0
    total = 0
    for run in segments:
        times = run.seconds
        if any(not isclose(b - a, step, rel_tol=1e-12) for a, b in pairwise(times)):
            raise ValueError("Split runs at gaps or irregular spacing")
        y = run.values

        def difference(i, y=y):
            return _scaled(y[i + m]) - _scaled(y[i])

        if len(y) < 2 * m:
            continue
        window = sum(map(difference, range(m)))
        total += window * window
        count += 1
        for i in range(len(y) - 2 * m):
            window += difference(i + m) - difference(i)
            total += window * window
            count += 1
    return AllanDeviation(
        step * m,
        count,
        _root_ratio(total, 2 * count * m * m * _SQUARE) if count else None,
    )
