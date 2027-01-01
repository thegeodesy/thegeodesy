"""Bandwise interpolation of complex station admittances."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np

from thegeodesy import u

from ._constituents import _labels, _numeric


def _vector(values, size, *, integer=False):
    if isinstance(values, (list, tuple)):
        for value in values:
            if type(value) not in (float, int) and not isinstance(
                value, (np.integer, np.floating)
            ):
                raise TypeError("Supply plain numerical values")
        values = np.asarray(values)
    _numeric(values)
    if values.dtype.kind not in ("iu" if integer else "iuf"):
        raise TypeError("Expected integers" if integer else "Expected real values")
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite vector of the specified length")
    with np.errstate(over="raise", under="raise"):
        return values if integer else values.astype(float, copy=False)


def _quantity(values, size):
    if not isinstance(values, u.Quantity):
        raise TypeError("Supply quantities from the shared registry")
    if values._get_non_multiplicative_units():
        raise ValueError("Supply linear units")
    data = values.magnitude
    _numeric(data)
    if data.shape != (size,) or not np.isfinite(data).all():
        raise ValueError("Expected one finite value per name")
    return data


def _interpolate(x, y, target, method):
    if np.any(np.diff(x) <= 0):
        raise ValueError("Anchor frequencies must be distinct within each band")
    if method == "linear":
        return np.interp(target, x, y)
    if x.size < 4:
        raise ValueError("Cubic interpolation needs at least four anchors")
    from scipy.interpolate import CubicSpline

    # Differentiate the local quadratic at each outer knot using divided
    # differences. The spacing is generally unequal.
    spacing = np.diff(x)
    slopes = np.diff(y) / spacing
    curvature = np.diff(slopes) / (x[2:] - x[:-2])
    left = slopes[0] - spacing[0] * curvature[0]
    right = slopes[-1] + spacing[-1] * curvature[-1]
    spline = CubicSpline(x, y, bc_type=((1, left), (1, right)))
    result = spline(target.clip(x[0], x[-1]))
    result[target <= x[0]] = y[0]
    result[target >= x[-1]] = y[-1]
    return result


def expand_admittance(
    coefficients, *, lines, frequencies, heights, bands, anchors, offsets, rules
):
    """Expand complex station coefficients over a supplied tidal catalogue.

    Parameters
    ----------
    coefficients : pint.Quantity of shape (m,)
        Station coefficients A exp(-iL) in a common linear unit, ordered
        like `anchors`. L is Greenwich phase lag in radians.
    lines : sequence of str
        Unique names of n catalogue lines. Combine contributions to the
        same argument and select the required lines before calling.
    frequencies : array_like of shape (n,)
        Fixed signed frequencies in degrees per day in catalogue order.
    heights : pint.Quantity of shape (n,)
        Signed real potential heights in a common length unit.
    bands : array_like of int of shape (n,)
        Band identifiers in catalogue order.
    anchors : sequence of str
        Unique line names for the m supplied coefficients. Each band
        requires at least one anchor. Anchor heights must be nonzero
        and anchor frequencies distinct within each band.
    offsets : array_like of int of shape (m,)
        Phase offsets in quarter turns from each bare argument to the
        Greenwich argument used by its supplied coefficient.
    rules : mapping
        Each band maps to a pair (method, phase in integer quarter turns)
        for inferred lines. Choose 'linear' for piecewise linear interpolation
        (constant with one anchor) or 'cubic' for a cubic spline with four
        or more anchors. For signed degree-two HW95 heights the phases for
        long-period, diurnal and semidiurnal bands are 2, 1 and 0.

    Returns
    -------
    pint.Quantity of shape (n,)
        Physical coefficients in catalogue order and the input coefficient
        unit, including phase offsets. Use bare line phasors with
        `synthesise_constituents`. Do not remodulate explicit satellites.

    Notes
    -----
    Following the HARTID approach (Agnew, 2012, SPOTL, HARTID theory,
    https://escholarship.org/uc/item/954322pg), interpolate the real and
    imaginary parts of each coefficient divided by its absolute potential
    height within its band. Hold the ends constant. Cubic endpoint slopes
    come from the nearest three knots. Multiply by signed target height
    and the band phase factor. At supplied lines use the original
    coefficient times its own phase factor instead, even for zero response.
    Admittance outside the anchor interval is an extrapolation assumption.
    Use units that keep both the admittances and intermediate products
    within double precision range. Detected floating-point underflow or
    overflow raises FloatingPointError.

    Examples
    --------
    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import expand_admittance
    >>> expanded = expand_admittance(
    ...     np.array([2., 6.]) * u.mm, anchors=["A", "B"], offsets=[0, 0],
    ...     lines=["A", "X", "B"], frequencies=[1., 2., 3.],
    ...     heights=np.array([1., -0.5, 1.]) * u.m,
    ...     bands=[0, 0, 0], rules={0: ("linear", 0)})
    >>> expanded.magnitude
    array([ 2.+0.j, -2.+0.j,  6.+0.j])
    """
    names = _labels(lines)
    supplied = _labels(anchors)
    n, m = len(names), len(supplied)
    index = {name: i for i, name in enumerate(names)}
    if not index.keys() >= set(supplied):
        raise ValueError("Unknown anchor line")
    knots = np.array([index[name] for name in supplied])
    f = _vector(frequencies, n)
    band = _vector(bands, n, integer=True)
    turns = _vector(offsets, m, integer=True)
    h = _vector(_quantity(heights, n), n)
    if not heights.check("[length]") or np.any(h[knots] == 0):
        raise ValueError("Supply length heights with nonzero anchor values")
    with np.errstate(over="raise", under="raise"):
        c = _quantity(coefficients, m).astype(complex)
    if not isinstance(rules, Mapping) or set(rules) != set(band):
        raise ValueError("Supply exactly one rule for each band")
    result = np.empty(n, dtype=complex)
    with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
        admittance = c / np.abs(h[knots])
        for key, (method, phase) in rules.items():
            if isinstance(key, bool) or not isinstance(key, Integral):
                raise TypeError("Band keys must be integers")
            if (
                method not in ("linear", "cubic")
                or not isinstance(phase, Integral)
                or isinstance(phase, bool)
            ):
                raise ValueError("Expected an interpolation method and integer phase")
            selected = band == key
            ids = np.flatnonzero(selected[knots])
            if not ids.size:
                raise ValueError("Missing anchor in band")
            order = ids[np.argsort(f[knots[ids]])]
            response = _interpolate(
                f[knots[order]], admittance[order], f[selected], method
            )
            result[selected] = response * h[selected] * (1j ** (int(phase) % 4))
        result[knots] = c * np.array([1j ** (int(t) % 4) for t in turns])
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite expanded coefficient")
    return u.Quantity(result, coefficients.units)
