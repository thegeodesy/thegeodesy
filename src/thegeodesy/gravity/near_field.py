"""Static attraction of supplied thin surface loads at a single epoch."""

from decimal import (
    ROUND_HALF_EVEN,
    Context,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction

import numpy as np

from thegeodesy import u

from ._attraction import _gravitational_constant
from ._harmonics import _constant
from ._normal import _ACCEL, _values
from ._polygon import solid_angle
from ._rings import ring_weights

# Start each calculation from the same settings, including the inner
# precision changes for polygon phases and antipodal ring endpoints.
_ARITHMETIC = Context(
    prec=28,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


def ring_attraction(edges, surface_density, *, radius, height, gravitational_constant):
    r"""Return radial downward attraction by concentric spherical rings.

    Parameters
    ----------
    edges : pint.Quantity
        Increasing great-circle distances in metres from the sub-observer
        point, shape (n+1,), between zero and half the circumference.
    surface_density : pint.Quantity
        Signed mass per spherical area in kg/m², scalar or shape (n,).
        Supply each ring's azimuthal mean (including dry sectors as zero),
        taken constant across its width. Outside the edges the load is zero.
    radius : pint.Quantity
        Positive scalar radius of the spherical sheet in metres.
    height : pint.Quantity
        Positive scalar radial height above the sheet in metres.
    gravitational_constant : pint.Quantity
        Positive scalar G in m³/(kg s²).

    Returns
    -------
    pint.Quantity
        Scalar inward acceleration in m/s², without a correction sign.

    Raises
    ------
    TypeError, ValueError
        For missing or incompatible units, masked, non-real or non-finite
        inputs, invalid shapes, bounds or non-positive scales.
    FloatingPointError
        For arithmetic outside floating-point range.

    Notes
    -----
    For radius :math:`a`, observer radius :math:`b=a+h` and polar angle
    :math:`t`, Newton's law gives the weight
    :math:`2\pi a^2 (b-a\cos t)\sin t\,dt/d^3` at range :math:`d`.
    Substituting :math:`d^2=h^2+4ab\sin^2(t/2)` gives the primitive
    :math:`\pi a[d-(b^2-a^2)/d]/b^2`. Thus only the radial variation
    of the supplied mean load needs quadrature.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import constants
    >>> from thegeodesy.gravity.near_field import ring_attraction
    >>> g = ring_attraction([0, 1]*u.km, 1*u.kg/u.m**2, radius=6371*u.km,
    ...                     height=1*u.m, gravitational_constant=constants.G)
    >>> float(g.m_as(u.m/u.s**2)) > 0
    True
    """
    with localcontext(_ARITHMETIC), np.errstate(all="raise"):
        weights = ring_weights(edges, _constant(radius, u.m), _constant(height, u.m))
        density = _values(surface_density, u.kg / u.m**2)
        if density.ndim and density.shape != weights.shape:
            raise ValueError("Supply a scalar or one density per ring")
        constant = _gravitational_constant(gravitational_constant)
        # A weight can be smaller than binary64 while its loaded attraction
        # is representable. Preserve its exponent and allow signed cancellation.
        total = sum(
            Fraction(*weight.as_integer_ratio()) * Fraction(load)
            for weight, load in zip(
                weights, np.broadcast_to(density, weights.shape), strict=True
            )
        )
        product = Fraction(constant) * total
        try:
            result = float(product)
        except OverflowError as error:
            raise FloatingPointError("Ring attraction out of range") from error
        if not result and product:
            raise FloatingPointError("Ring attraction underflow")
        return result * _ACCEL


def polygon_attraction(
    exterior, surface_density, *, height, gravitational_constant, holes=()
):
    """Return downward attraction by a uniform local planar polygon.

    Parameters
    ----------
    exterior : pint.Quantity
        Simple boundary of shape (n, 2) in metres, with at least three
        distinct vertices. Supply orthogonally projected east and north
        offsets in the horizontal tangent plane centred below the observer.
        Edges are straight. Either winding and optional closure are accepted.
    surface_density : pint.Quantity
        Signed scalar mass per planar area in kg/m².
    height : pint.Quantity
        Positive scalar normal distance in metres above the plane.
        Zero is excluded even outside the load.
    gravitational_constant : pint.Quantity
        Positive scalar G in m³/(kg s²).
    holes : iterable of pint.Quantity, optional
        Disjoint interior boundaries in the same format, subtracted
        regardless of winding. By default there are no holes.

    Returns
    -------
    pint.Quantity
        Scalar downward acceleration in m/s². Positive mass attracts down.

    Raises
    ------
    TypeError, ValueError
        For invalid units, masked, non-real or non-finite inputs, wrong
        shapes, non-positive scales, repeated vertices or zero area.
    FloatingPointError
        For arithmetic outside floating-point range or failure of the
        solid angle to converge.

    Notes
    -----
    The caller supplies simple rings and verifies containment and
    non-intersection. Curvature and projection distortion are neglected.
    Newton's vertical kernel h/d³ times area is the solid angle element.
    Combine oriented triangles from the vertical projection using the
    determinant formula [1]_. Opposite winding subtracts the holes before
    evaluating the angle of the remaining sheet.

    References
    ----------
    .. [1] Van Oosterom, A. and Strackee, J. (1983). The solid angle of
       a plane triangle. IEEE Transactions on Biomedical Engineering,
       BME-30, 125-126. https://doi.org/10.1109/TBME.1983.325207

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import constants
    >>> from thegeodesy.gravity.near_field import polygon_attraction
    >>> square = [[-1,-1], [1,-1], [1,1], [-1,1]] * u.m
    >>> g = polygon_attraction(square, 1*u.kg/u.m**2, height=1*u.m,
    ...                        gravitational_constant=constants.G)
    >>> round(float(g.m_as(u.m/u.s**2)), 12)
    1.4e-10
    """
    with localcontext(_ARITHMETIC), np.errstate(all="raise"):
        density = _values(surface_density, u.kg / u.m**2)
        if density.ndim:
            raise ValueError("Supply a scalar density")
        angle = solid_angle(exterior, holes, _constant(height, u.m))
        # The solid angle alone can be smaller than the least subnormal.
        # Keep both scale factors exact until the acceleration is rounded.
        constant = _gravitational_constant(gravitational_constant)
        product = Fraction(angle) * Fraction(float(density)) * Fraction(constant)
        try:
            result = float(product)
        except OverflowError as error:
            raise FloatingPointError("Polygon attraction out of range") from error
        if not result and product:
            raise FloatingPointError("Polygon attraction underflow")
        return result * _ACCEL
