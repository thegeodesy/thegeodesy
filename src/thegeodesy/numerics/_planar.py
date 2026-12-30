"""Inverse-distance kernels in a Cartesian plane."""

# Cell validation and inverse-cube integration adapted from PyGeoid.
# Copyright (c) 2017 Ilya Oshchepkov. Distributed under the MIT licence (LICENSE).

from typing import NamedTuple

import numpy as np

from ._coefficients import _real


class _Span(NamedTuple):
    """One cell interval, reflected to put its centre on the positive side."""

    lower: np.ndarray
    upper: np.ndarray
    centre: np.ndarray
    width: np.ndarray


def _span(offset, width, exponent):
    centre = np.ldexp(abs(offset), -exponent)
    width = np.ldexp(width, -exponent)
    lower, upper = centre - width / 2, centre + width / 2
    if np.any(lower == upper):
        raise ValueError("Cannot resolve the cell edges in float64")
    return _Span(lower, upper, centre, width)


def _gap(a, b, t, ra, rb):
    """Evaluate ra + rb - (b - a) without subtracting nearby distances."""
    # Rationalise ra + a on the negative half-axis, and rb - b everywhere.
    left = np.divide(t, ra + abs(a), out=np.zeros_like(ra), where=a < 0)
    return np.where(a < 0, t * left, ra + a) + t * (t / (rb + b))


def _edges(along, across, radii, gradient):
    """Return the difference of two edge integrals or their total outward flux."""
    a, b, _, width = along
    c, d, centre, height = across
    ac, bc, ad, bd = radii

    # Write S(t) = hypot(a,t) + hypot(b,t). The line integral F(t)
    # is log((S(t) + width) / (S(t) - width)). Form F(c) - F(d)
    # with a single log1p and rationalise S(d) - S(c) using d² - c².
    change = 2 * centre * height * (1 / (ac + ad) + 1 / (bc + bd))
    gap = _gap(a, b, c, ac, bc)
    # A singular edge (gap = 0) has zero normal flux. The gradient
    # excludes this case at validation.
    ratio = np.divide(
        2 * width * change,
        gap * (ad + bd + width),
        out=np.zeros_like(gap),
        where=gap != 0,
    )
    difference = np.log1p(ratio)
    if gradient:
        return -difference

    far = np.log1p(2 * width / _gap(a, b, d, ad, bd))
    return height * far - c * difference


def _inverse_cube(x, y):
    """Take both divided differences of -r/(xy) without axis singularities."""
    # Use the axis of greater clearance first so that a and b are positive.
    swap = x.lower < y.lower
    a, b = np.where(swap, y.lower, x.lower), np.where(swap, y.upper, x.upper)
    c, d = np.where(swap, x.lower, y.lower), np.where(swap, x.upper, y.upper)

    # After the first difference at t, the primitive is proportional to
    # t / (b hypot(a,t) + a hypot(b,t)). In the second difference,
    # rationalise d rc - c rd whenever its terms have the same sign.
    def divided(t):
        rc, rd = np.hypot(t, c), np.hypot(t, d)
        same = c > 0
        direct = (d * rc - c * rd) / (t * np.where(same, 1, d - c))
        rational = t * (c + d) / np.where(same, d * rc + c * rd, 1)
        return rc, rd, np.where(same, rational, direct)

    ac, ad, first = divided(a)
    bc, bd, second = divided(b)
    return (a + b) * (first + second) / ((b * ac + a * bc) * (b * ad + a * bd))


def _cell_mean(x, y, cell, kernel):
    widths = _real(cell)
    if widths.shape != (2,) or np.any(widths <= 0):
        raise ValueError("Supply two positive cell widths in metres")

    # Scale by an exact power of two before forming products of distances.
    scale = np.maximum(np.maximum(abs(x), abs(y)), max(widths))
    exponent = np.frexp(scale)[1]
    horizontal = _span(x, widths[0], exponent)
    vertical = _span(y, widths[1], exponent)
    if kernel != "inverse_distance" and np.any(
        (horizontal.lower <= 2 * np.spacing(horizontal.width))
        & (vertical.lower <= 2 * np.spacing(vertical.width))
    ):
        raise ValueError("The cell must exclude the origin for this kernel")

    if kernel == "inverse_cube":
        return np.ldexp(_inverse_cube(horizontal, vertical), -3 * exponent)

    a, b = horizontal.lower, horizontal.upper
    c, d = vertical.lower, vertical.upper
    ac, bc = np.hypot(a, c), np.hypot(b, c)
    ad, bd = np.hypot(a, d), np.hypot(b, d)
    gradient = kernel == "gradient"
    ix = _edges(vertical, horizontal, (ac, ad, bc, bd), gradient)
    iy = _edges(horizontal, vertical, (ac, bc, ad, bd), gradient)
    area = horizontal.width * vertical.width
    if gradient:
        return (
            np.ldexp(np.sign(x) * ix / area, -2 * exponent),
            np.ldexp(np.sign(y) * iy / area, -2 * exponent),
        )
    return np.ldexp((ix + iy) / area, -exponent)


def planar_kernel(x, y, *, kernel="inverse_distance", cell=None):
    r"""Evaluate an inverse-distance kernel at a point or average it over a rectangle.

    Parameters
    ----------
    x, y : array_like
        Finite Cartesian offsets in metres, source minus evaluation point.
        The inputs broadcast together. For a cell, supply its centre.
    kernel : {"inverse_distance", "gradient", "inverse_cube"}, optional
        Select :math:`1/r` (default), its gradient with respect to the
        source coordinates, or :math:`1/r^3`.
    cell : array_like, optional
        Two positive, finite side lengths in metres, shape (2,), in x, y
        order. The sides follow the coordinate axes. Omit for point values.

    Returns
    -------
    float or numpy.ndarray or tuple
        Values in the broadcast shape. Inverse distance has units m⁻¹
        and inverse cube has units m⁻³. The gradient is a pair of x and
        y derivatives in m⁻². Supply and interpret all values as magnitudes.

    Raises
    ------
    TypeError
        For masked, unit-bearing or non-real inputs.
    ValueError
        For invalid shapes, non-finite values, an unknown kernel, unresolved
        cell edges or a coincident point. Gradient and inverse-cube cells
        must exclude the origin, including the boundary. A clearance within
        two float64 spacings of each side length counts as contact to allow
        for round-off in conversion to metres.
    FloatingPointError
        If an intermediate value or result overflows or underflows float64,
        for example at an extreme cell aspect ratio.

    Notes
    -----
    For :math:`r=\sqrt{x^2+y^2}`, differentiating with respect to the
    source gives :math:`\nabla(1/r)=-(x,y)/r^3`. Differentiation at the
    evaluation point reverses both signs. These are the geometric factors
    of Hirt et al. [1]_, Eqs. (22), (48) and (58), with the factors of two
    removed from the first two and the derivatives in Cartesian order.

    The mean is the integral divided by area [1]_, Sect. 4.7. Here we use
    :math:`\nabla\cdot((x,y)/r)=1/r` and integrate the outward flux along
    the four edges. The omitted flux around the origin tends to zero with
    the radius, so even the central cell has a finite inverse-distance
    mean. For each derivative take the difference of the integrals of
    :math:`1/r` on opposite edges. For the inverse cube use the mixed
    primitive :math:`-r/(xy)`. Rationalising the differences preserves
    small distant cells and removes the apparent poles on the axes.

    References
    ----------
    .. [1] Hirt, C., Featherstone, W. E. and Claessens, S. J. (2011).
       On the accurate numerical evaluation of geodetic convolution
       integrals. Journal of Geodesy, 85, 519-538.
       https://doi.org/10.1007/s00190-011-0451-5

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.metrology import magnitude_in
    >>> from thegeodesy.numerics import planar_kernel
    >>> x = magnitude_in(300 * u.cm, u.m)
    >>> gx, gy = planar_kernel(x, 4, kernel="gradient")
    >>> float(gx), float(gy)
    (-0.024, -0.032)
    >>> round(float(planar_kernel(0, 0, cell=(2, 2))), 6)
    1.762747
    """
    if not isinstance(kernel, str) or kernel not in (
        "inverse_distance",
        "gradient",
        "inverse_cube",
    ):
        raise ValueError("Unknown planar kernel")
    x, y = np.broadcast_arrays(_real(x), _real(y))
    with np.errstate(all="raise"):
        if cell is not None:
            return _cell_mean(x, y, cell, kernel)
        r = np.hypot(x, y)
        if np.any(r == 0):
            raise ValueError("Point kernel is singular at the origin")
        if kernel == "gradient":
            return -x / r / r / r, -y / r / r / r
        if kernel == "inverse_cube":
            return r**-3
        return 1 / r
