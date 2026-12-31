"""Newtonian weights for concentric spherical zones."""

from decimal import Decimal, localcontext

import numpy as np

from thegeodesy import u

from ._normal import _values


def ring_weights(edges, radius, height):
    arc = _values(edges, u.m)
    if (
        arc.ndim != 1
        or arc.size < 2
        or arc[0] < 0
        or (radius <= np.finfo(float).max / np.pi and arc[-1] > np.pi * radius)
        or np.any(np.diff(arc) <= 0)
    ):
        raise ValueError(
            "Supply increasing arc lengths from zero to at most pi times the radius"
        )

    # Scale by the larger length before forming products. Keep the height
    # independently even when the observer radius rounds to the sheet radius.
    scale = np.longdouble(max(radius, height))
    sheet = np.longdouble(radius) / scale
    offset = np.longdouble(height) / scale
    observer = sheet + offset
    lengths = arc.astype(np.longdouble)
    angle = lengths / radius
    chord = 2 * np.sqrt(sheet * observer) * np.sin(angle / 2)
    distance = np.hypot(offset, chord)
    left, right = distance[:-1], distance[1:]

    # Rationalise the range difference to retain thin, distant rings.
    half_width = np.diff(lengths) / radius / 2
    # Evaluate sin(left + half_width) without rounding the midpoint to
    # either edge. Near the antipode even arc/radius loses significant
    # digits, so reduce the original arc lengths against pi first.
    start = angle[:-1]
    sine = np.sin(start) * np.cos(half_width) + np.cos(start) * np.sin(half_width)
    with localcontext() as context:
        context.prec = 60
        pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
        diameter = 2 * Decimal.from_float(radius)
        for i in np.flatnonzero(start > np.pi - 1e-4):
            span = Decimal.from_float(arc[i]) + Decimal.from_float(arc[i + 1])
            sine[i] = np.sin(float(pi - span / diameter))
    delta = 4 * sheet * observer * sine * np.sin(half_width) / (left + right)
    return (
        np.pi
        * (sheet / observer)
        * (delta / observer)
        * (1 + (offset / left) * ((observer + sheet) / right))
    )
