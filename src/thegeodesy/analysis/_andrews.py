"""Redescending location for a single group of observations."""

from dataclasses import dataclass
from math import fsum, sqrt
from numbers import Integral
from statistics import NormalDist

import numpy as np
from pint import Quantity

from ._implicit import ConvergenceError

_A = 1.339
_QUARTILE = NormalDist().inv_cdf(0.75)


@dataclass(frozen=True, slots=True)
class AndrewsLocation:
    """Location and scatter of independent, equally precise observations.

    Attributes
    ----------
    location : pint.Quantity
        Fitted scalar in the input unit.
    standard_error : pint.Quantity
        H1 standard error of the location in the input unit. This estimates
        sampling precision only. Shared errors are outside this model.
    scale : pint.Quantity
        Normal-consistent median absolute residual in the input unit.
    weights : numpy.ndarray
        Final dimensionless weights in input order, each between zero and
        one. Zero denotes exclusion. These are unnormalised fitting weights,
        unsuitable for propagating source uncertainty as fixed coefficients.
    iterations : int
        Number of location updates including the convergence check.
    """

    location: Quantity
    standard_error: Quantity
    scale: Quantity
    weights: np.ndarray
    iterations: int


def _sample(values):
    from thegeodesy.metrology import u

    if not isinstance(values, u.Quantity):
        raise TypeError("Expected a vector with a common unit")
    if u.Quantity(0, values.units).to_base_units().magnitude != 0:
        raise ValueError("Supply a linear unit")
    raw = np.asarray(values.magnitude)
    if np.ma.is_masked(values.magnitude) or raw.dtype.kind not in "iuf":
        raise TypeError("Expected unmasked real observations")
    if raw.ndim != 1 or raw.size < 2 or not np.isfinite(raw).all():
        raise ValueError("Expected at least two finite observations in a vector")

    # Power-of-two scaling keeps differences and their sums in range.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        data = raw.astype(float)
        exponent = int(np.frexp(np.max(np.abs(data)))[1])
        scaled = np.ldexp(data, -exponent)
        centre = np.partition(scaled, data.size // 2)[data.size // 2]
        offsets = scaled - centre
        if (
            not np.isfinite(data).all()
            or not np.array_equal(data.astype(raw.dtype), raw)
            or not np.array_equal(np.ldexp(scaled, exponent), data)
            or np.unique(offsets).size != np.unique(data).size
        ):
            raise ValueError("Cannot resolve observations in binary64")
    return offsets, centre, exponent


def _wave(residual):
    scale = np.median(np.abs(residual)) / _QUARTILE
    if not scale > 0:
        raise ValueError("Andrews' wave requires a positive residual scale")
    if scale < np.finfo(float).tiny:
        raise ValueError("Cannot resolve residual scale in binary64")
    inside = np.abs(residual) < np.pi * _A * scale
    phase = residual[inside] / (_A * scale)
    weights = np.zeros_like(residual)
    weights[inside] = np.sinc(phase / np.pi)
    return scale, inside, phase, weights


def andrews_location(values, *, max_iterations=100):
    r"""Fit one location by iteratively reweighted least squares with Andrews' wave.

    Parameters
    ----------
    values : pint.Quantity
        Vector of at least two finite independent observations of equal
        precision in one linear unit. Retains the input sign convention.
    max_iterations : int, optional
        Positive limit on updates, by default 100.

    Returns
    -------
    AndrewsLocation
        Local solution starting at the arithmetic mean. Redescending
        weights can give several solutions for a multimodal sample.

    Raises
    ------
    TypeError
        For missing units, masked or non-real observations or a noninteger limit.
    ValueError
        For invalid shape, range, units or limit, zero residual scale,
        an unresolved cutoff or a singular or unstable location.
    ConvergenceError
        If the update exceeds the iteration limit.

    Notes
    -----
    At each step divide the median absolute residual by the upper standard
    normal quartile to obtain scale :math:`s`. For residual :math:`r` use
    :math:`t=r/(1.339s)`. The weight is :math:`\sin(t)/t` for
    :math:`|t|<\pi` (one at zero) and zero elsewhere [1]_. Stop when
    the absolute location update is at most :math:`10^{-12}s`.
    If a location change of this tolerance could alter membership at
    the cutoff, the fit is refused because the score derivative jumps.
    The H1 covariance [2]_ uses all rows, including zero scores, with
    :math:`n-1` residual degrees of freedom for the intercept.

    References
    ----------
    .. [1] statsmodels, `AndrewWave <https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.AndrewWave.html>`_.
    .. [2] statsmodels, `RLMResults <https://www.statsmodels.org/stable/generated/statsmodels.robust.robust_linear_model.RLMResults.html>`_, H1.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.analysis import andrews_location
    >>> fit = andrews_location([9, 10, 11] * u.m)
    >>> float(fit.location.m_as(u.m))
    10.0
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral):
        raise TypeError("Expected an integer iteration limit")
    if max_iterations < 1:
        raise ValueError("Expected a positive iteration limit")
    x, centre, exponent = _sample(values)
    n = x.size
    location = fsum(x) / n
    for _iteration in range(1, int(max_iterations) + 1):
        residual = x - location
        scale, inside, phase, weights = _wave(residual)
        update = fsum(weights * residual) / fsum(weights)
        if abs(update) <= 1e-12 * scale:
            break
        location += update
    else:
        raise ConvergenceError(max_iterations, method="Andrews' wave")

    # The derivative jumps at the cutoff. A change d in location moves
    # the absolute residual by at most d and the median by at most d.
    tolerance = (1 + np.pi * _A / _QUARTILE) * 1e-12 * scale
    if np.any(np.abs(np.abs(residual) - np.pi * _A * scale) <= tolerance):
        raise ValueError("Weight unresolved at the Andrews cutoff")

    # H1 for a single intercept. The derivative is zero outside the support.
    derivative = np.zeros(n)
    derivative[inside] = np.cos(phase)
    slope = fsum(derivative) / n
    if slope <= np.finfo(float).eps:
        raise ValueError("Unstable Andrews location")
    correction = 1 + fsum((derivative - slope) ** 2) / (n * slope) ** 2
    error = (
        correction
        * scale
        / slope
        * sqrt(fsum((_A * np.sin(phase)) ** 2) / (n * (n - 1)))
    )

    def restore(value):
        with np.errstate(over="ignore", under="ignore"):
            result = np.ldexp(value, exponent)
        if not np.isfinite(result) or (value != 0 and result == 0):
            raise ValueError("Result outside binary64 range")
        return values.__class__(result, values.units)

    weights.setflags(write=False)
    return AndrewsLocation(
        restore(centre + location), restore(error), restore(scale), weights, _iteration
    )
