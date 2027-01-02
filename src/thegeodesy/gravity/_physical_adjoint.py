"""Internal scaled transpose of paired exterior gravitational field channels."""

import numpy as np

from thegeodesy.numerics._coefficients import Harmonics, _degree, _real, harmonic_size
from thegeodesy.numerics._legendre import (
    _extended_rows,
    _latitudes,
    _scaled_sum,
)
from thegeodesy.numerics._synthesis import _longitude_factors

from ._extended_field import _physical_band
from ._scaled_weights import _degree_weights, _multiply, _sum


def _add(a, b):
    return _scaled_sum(*a, *b, scaled=True)


def _negative(a):
    return -a[0], a[1]


def _physical_adjoint(
    degree,
    latitude,
    longitude,
    radius,
    mass,
    a,
    *,
    potential,
    radial,
    north,
    east,
    radial_curvature,
    block_size=64,
):
    """Transpose five physical channels to packed phase-free 4pi coefficients.

    Internal, non-rotating kernel; numerical SI magnitudes only. Latitude
    and east longitude are geocentric radians, radius and reference radius
    a are metres, and mass denotes GM in m³/s². Coordinate arrays must
    have the same shape or be scalar; each cotangent must have the paired
    shape. Supply zeros for unused channels. The output uses the ordinary
    cosine/sine coefficient inner product and the outward radial sign.
    The upper limit matches the opt-in forward evaluation.

    Scale physical weights, cotangents and latitude/longitude factors
    before restoration, accumulating each packed entry across blocks in
    binary-scaled form. Working site arrays grow as block_size * degree,
    plus two packed mantissa and exponent arrays. No dense site matrix.
    """
    degree = _physical_band(degree, None)
    block_size = _degree(block_size)
    if not block_size:
        raise ValueError("Block size must be positive")
    phi, lam, r = _latitudes(latitude), _real(longitude), _real(radius)
    mass, a = _real(mass), _real(a)
    shapes = {v.shape for v in (phi, lam, r) if v.ndim}
    if (
        len(shapes) > 1
        or not all(v.size for v in (phi, lam, r))
        or np.any(r <= 0)
        or mass.ndim
        or a.ndim
        or mass <= 0
        or a <= 0
    ):
        raise ValueError("Expected paired sites and positive scalar physical constants")
    phi, lam, r = np.broadcast_arrays(phi, lam, r)
    values = tuple(map(_real, (potential, radial, north, east, radial_curvature)))
    if any(v.shape != phi.shape for v in values):
        raise ValueError("Expected one cotangent per paired site in each channel")

    mantissa = np.zeros((2, harmonic_size(degree)))
    # A degree-3660 power of a ratio of binary64 radii, even combined with
    # a sectorial seed and cotangent, requires fewer than 2**31 exponent bits.
    exponent = np.zeros(mantissa.shape, dtype=np.int32)
    orders = np.arange(degree + 1)
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for start in range(0, phi.size, block_size):
            part = slice(start, start + block_size)
            lat = phi.flat[part]
            co, si = _longitude_factors(lam.flat[part][:, None], orders)
            quadratures = np.frexp(co), np.frexp(si)
            v, g, n, e, rr = (np.frexp(z.flat[part][:, None]) for z in values)
            offset = 0
            rows = _extended_rows(degree, lat, gradient=True, scaled=True)
            weights = _degree_weights(degree, r.flat[part], mass, a)
            for (k, p, dn, de), (base, grad, curvature) in zip(
                rows, weights, strict=True
            ):
                stop = offset + k + 1
                outward = _multiply(grad, np.frexp(-(k + 1.0)))
                common = _add(
                    _add(_multiply(v, base), _multiply(g, outward)),
                    _multiply(rr, curvature),
                )
                aligned = _add(_multiply(p, common), _multiply(dn, _multiply(n, grad)))
                transverse = _multiply(de, _multiply(e, grad))
                c, s = ((m[:, : k + 1], x[:, : k + 1]) for m, x in quadratures)
                columns = (
                    _add(_multiply(aligned, c), _negative(_multiply(transverse, s))),
                    _add(_multiply(aligned, s), _multiply(transverse, c)),
                )
                for channel, terms in enumerate(columns):
                    block = _sum(*terms, axis=0)
                    m = mantissa[channel, offset:stop]
                    x = exponent[channel, offset:stop]
                    m[:], x[:] = _add((m, x), block)
                offset = stop
        np.ldexp(mantissa, exponent, out=mantissa)
    del exponent
    return Harmonics(*mantissa)
