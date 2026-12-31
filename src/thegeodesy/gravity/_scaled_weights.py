"""Exponent-aware physical degree and order products for paired evaluation."""

import numpy as np

from thegeodesy.numerics._legendre import _extended_rows, _scaled_sum
from thegeodesy.numerics._synthesis import _longitude_factors


def _multiply(a, b):
    m, shift = np.frexp(a[0] * b[0])
    return m, a[1] + b[1] + shift


def _divide(a, b):
    m, shift = np.frexp(a[0] / b[0])
    return m, a[1] - b[1] + shift


def _sum(values, exponents, axis):
    # Align nonzero terms to the largest exponent, reducing in binary64.
    # All-zero reductions use exponent zero, irrespective of zero seeds.
    largest = np.max(
        np.where(values != 0, exponents, np.iinfo(np.int64).min),
        axis=axis,
        keepdims=True,
    )
    largest = np.where(np.any(values != 0, axis=axis, keepdims=True), largest, 0)
    offset = np.where(values != 0, exponents - largest, 0)
    m, shift = np.frexp(np.sum(np.ldexp(values, offset), axis=axis))
    return m, largest.squeeze(axis=axis) + shift


def _phase(c, s, cos, sin):
    # Combine quadratures before introducing the common basis and weights.
    # This preserves exact cancellations of the two represented products.
    return _scaled_sum(
        *_multiply(np.frexp(c), np.frexp(cos)),
        *_multiply(np.frexp(s), np.frexp(sin)),
        scaled=True,
    )


def _coefficient_bits(field):
    """Estimate the binary range of nonzero coefficients in bounded strips."""
    if field.degree >= 1024:
        return 0  # This range always uses the scaled recurrence.
    bits = 0
    for channel in (field.cosine, field.sine):
        for start in range(0, len(channel), 65536):
            _, exponents = np.frexp(channel[start : start + 65536])
            bits = max(bits, int(np.max(abs(exponents))))
    return bits


def _needs_scaled_weights(
    degree, a, r, mass, *, latitude, coefficient_bits, longitude=None
):
    """Choose extended arithmetic before any intermediate product is lost."""
    if degree >= 1024:
        return True
    log_r = np.log2(r)
    radial = abs(np.log2(a) - log_r) * max(1, degree)
    if (
        np.any(radial > 600)
        or np.any(abs(np.log2(mass) - 3 * log_r) > 600)
        or np.any(abs(np.log2(mass) - log_r) > 600)
    ):
        return True
    if degree:
        # A sectorial term contains cos(phi)**degree. Exact poles use
        # analytical zeros. Near the equator and prime meridian a small
        # nonzero trigonometric factor can also need a separate exponent.
        cosine = np.where(abs(latitude) == np.pi / 2, 1.0, np.cos(latitude))
        radial = radial - degree * np.log2(cosine)
        for angle in (latitude, longitude):
            if angle is not None and np.any((angle != 0) & (abs(angle) < 2.0**-60)):
                return True
    # Reserve over 120 bits for phase, normalisation and derivative
    # factors and summation before applying the dimensional prefactor.
    return np.any(radial + coefficient_bits > 900)


def _degree_weights(degree, radius, mass, a):
    """Yield scaled GM/r, GM/r² and (n+1)(n+2)GM/r³ times (a/r)^n."""
    r = np.frexp(radius[:, None])
    ratio = _divide(np.frexp(a), r)
    v = _divide(np.frexp(mass), r)
    g = _divide(v, r)
    rr = _divide(g, r)
    power = np.frexp(np.ones_like(radius[:, None]))
    for n in range(degree + 1):
        curvature = _multiply(_multiply(power, rr), np.frexp(float((n + 1) * (n + 2))))
        yield _multiply(power, v), _multiply(power, g), curvature
        power = _multiply(power, ratio)


def _physical_sums(field, lat, lon, radius, mass, a, active):
    """Return physical V, radial, north, east and Vrr (omitting rotation)."""
    degree = field.degree
    cos, sin = _longitude_factors(lon[:, None], np.arange(degree + 1))
    totals = [
        (
            np.zeros((len(lat), degree + 1)),
            np.zeros((len(lat), degree + 1), dtype=np.int64),
        )
        if flag
        else None
        for flag in active
    ]
    start = 0
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        rows = _extended_rows(degree, lat, gradient=active[2], scaled=True)
        factors = _degree_weights(degree, radius, mass, a)
        for (n, p, north, east), (base, grad, curvature) in zip(
            rows, factors, strict=True
        ):
            end = start + n + 1
            c, s = field.cosine[start:end], field.sine[start:end]
            start = end
            if not (np.any(c) or np.any(s)):
                continue
            co, si = cos[:, : n + 1], sin[:, : n + 1]
            aligned = _phase(c, s, co, si)
            value = _sum(*_multiply(p, aligned), -1)
            horizontal = transverse = None
            if active[2]:
                horizontal = _sum(*_multiply(north, aligned), -1)
                transverse = _sum(*_multiply(east, _phase(s, -c, co, si)), -1)

            # The radial multipliers are independent of order. Apply
            # them to one common scaled degree sum before restoration.
            outward = _multiply(grad, np.frexp(-(n + 1.0)))
            for t, angular, weight in zip(
                totals,
                (value, value, horizontal, transverse, value),
                (base, outward, grad, grad, curvature),
                strict=True,
            ):
                if t is not None:
                    t[0][:, n], t[1][:, n] = _multiply(
                        angular, (weight[0][:, 0], weight[1][:, 0])
                    )
        return [None if t is None else np.ldexp(*_sum(*t, -1)) for t in totals]
