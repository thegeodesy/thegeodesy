"""Signed triangle sums for a local horizontal sheet."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import atan2

import numpy as np

from thegeodesy import u

from ._normal import _values


def _vertices(boundary):
    points = _values(boundary, u.m)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Supply east and north pairs")
    if len(points) and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Supply at least three vertices without repeated points")
    # Determine winding exactly even for narrow, nearly collinear rings.
    pairs = [(Fraction(x), Fraction(y)) for x, y in points]
    area = sum(
        x * v - y * u
        for (x, y), (u, v) in zip(pairs, pairs[1:] + pairs[:1], strict=True)
    )
    if not area:
        raise ValueError("Boundary has zero area")
    return points if area > 0 else points[::-1]


def _phase(boundaries, h):
    # Each projection triangle contributes the argument of a complex
    # factor (denominator, determinant) to half the solid angle. Multiply
    # before taking atan2 so even nearly complete hemispheres can cancel.
    real, imag = Decimal(1), Decimal(0)
    for points in boundaries:
        rays = []
        for east, north in points:
            x, y = Decimal.from_float(east), Decimal.from_float(north)
            norm = x * x + y * y + h * h
            rays.append((x, y, norm, norm.sqrt()))
        a, b, m, r = rays[-1]
        for x, y, n, s in rays:
            cross = a * y - b * x
            dot = a * x + b * y
            # Rationalise rs + dot for opposing horizontal directions.
            base = (
                r * s + dot
                if dot >= 0
                else (cross * cross + h * h * (m + n - h * h)) / (r * s - dot)
            )
            denominator = base + h * (r + s + h)
            real, imag = (
                real * denominator - imag * cross,
                imag * denominator + real * cross,
            )
            magnitude = max(abs(real), abs(imag))
            real, imag = real / magnitude, imag / magnitude
            a, b, m, r = x, y, n, s
    return real, imag


def solid_angle(exterior, holes, height):
    boundaries = [_vertices(exterior), *(_vertices(hole)[::-1] for hole in holes)]
    # A valid sheet subtends (0, 2π), so its half-angle needs no unwrapping.
    # For binary64 lengths the ratio of largest to smallest spans at
    # most 632 decades. The kernel times area can lose three such
    # spans (height and two area factors relative to distance).
    # Allow guard digits beyond that budget, but require agreement
    # between successive normalised phases even for subnormal angles.
    with localcontext() as context:
        h = Decimal.from_float(height)
        previous = None
        for precision in (72, 144, 288, 576, 1152, 2176, 2304):
            context.prec = precision
            real, imag = _phase(boundaries, h)
            if previous is not None and abs(imag) > Decimal(1).scaleb(40 - precision):
                old_real, old_imag = previous
                if abs(real - old_real) <= Decimal("1e-24") and abs(
                    imag - old_imag
                ) <= abs(imag) * Decimal("1e-24"):
                    break
            previous = real, imag
        else:
            raise FloatingPointError("Solid angle did not converge")
        if imag <= 0:
            raise ValueError("Holes must leave a positive solid angle")
        if real > 0 and imag < Decimal("1e-10"):
            return 2 * imag / real
        return 2 * atan2(float(imag), float(real))
