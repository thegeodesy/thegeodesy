"""Fully normalised Ferrers functions and angular derivatives."""

from typing import NamedTuple

import numpy as np

from ._coefficients import _degree, _real, harmonic_size


def legendre(degree, x):
    """Evaluate ordinary Legendre polynomials from P0 through P_degree.

    Parameters
    ----------
    degree : int
        Highest degree, non-negative.
    x : array_like
        Finite dimensionless arguments in [-1, 1].

    Returns
    -------
    numpy.ndarray
        Shape (degree+1, *x.shape), with P_n(1) = 1.
        The three-term recurrence follows NIST DLMF 14.10.3 at order zero.
    """
    degree = _degree(degree)
    x = _real(x)
    if np.any(abs(x) > 1):
        raise ValueError("Expected arguments in [-1, 1]")
    p = np.ones((degree + 1, *x.shape))
    if degree:
        p[1] = x
    for n in range(2, degree + 1):
        p[n] = ((2 * n - 1) * x * p[n - 1] - (n - 1) * p[n - 2]) / n
    return p


class LegendreTerms(NamedTuple):
    """Packed basis values, latitude derivatives and scaled longitude factors."""

    values: np.ndarray
    north: np.ndarray
    east: np.ndarray


def _latitudes(latitude):
    phi = _real(latitude)
    if not phi.size or np.any(abs(phi) > np.pi / 2):
        raise ValueError("Expected latitudes in [-pi/2, pi/2] radians")
    return phi


def _north(n, p):
    """Differentiate by coupling adjacent orders within degree n."""
    out = np.zeros_like(p)
    if n:
        m = np.arange(n, dtype=np.int64)
        factor = 0.5 * np.sqrt((n - m) * (n + m + 1))
        factor[0] *= np.sqrt(2)
        out[..., :-1] = factor * p[..., 1:]
        out[..., 1:] -= factor * p[..., :-1]
    return out


def _east(n, previous):
    """Form m P_nm/cos(phi) from degree n-1 without dividing at the axis."""
    out = np.zeros((*previous.shape[:-1], n + 1))
    if n:
        m = np.arange(1, n + 1)
        factor = 0.5 * np.sqrt((2 * n + 1) / (2 * n - 1))
        lower = factor * np.sqrt((n + m) * (n + m - 1))
        lower[0] *= np.sqrt(2)
        out[..., 1:] = lower * previous
        k = n - m[:-2]
        out[..., 1:-2] += factor * np.sqrt(k * (k - 1)) * previous[..., 2:]
    return out


# At the turning order m ~ n cos(phi), the diagonal may be as small as
# exp(-n/e), below binary64 at degree 2190. Delay underflow by scaling
# before multiplication. The power-of-two rescaling is exact for normals.
_SCALE = 2.0**900


def _band(degree):
    degree = _degree(degree)
    if degree > 2190:
        raise ValueError("Scaled associated functions support degrees 0 to 2190")
    return degree


def _scalar_band(degree):
    degree = _degree(degree)
    if degree > 3660:
        raise ValueError("Opt-in scalar synthesis supports degrees 0 to 3660")
    return degree


def _rows(degree, latitude, *, gradient, extended_degree=False):
    """Stream degree rows, retaining only the last two scaled rows."""
    degree = _scalar_band(degree) if extended_degree and not gradient else _band(degree)
    if degree > 2250:
        raise ValueError("Fixed-scale rows support degrees 0 to 2250")
    sine = np.sin(latitude)[..., None]
    cosine = np.where(abs(latitude) == np.pi / 2, 0.0, np.cos(latitude))
    axis = cosine < 1e-7
    if np.any(axis):
        # At these latitudes the sine may already round to unity.
        # Taylor expand P_n about the nearer endpoint. Through n=2250
        # the neglected quadratic term is below 5e-17 relative.
        distance = cosine**2 / (1 + abs(sine[..., 0]))
        sign = np.sign(sine[..., 0])
    else:
        axis = None
    older = np.empty((*latitude.shape, 0))
    last = np.full((*latitude.shape, 1), _SCALE)
    previous = older
    current = last / _SCALE
    for n in range(degree + 1):
        if n:
            m = np.arange(n, dtype=np.int64)
            work = np.empty((*latitude.shape, n + 1))
            diagonal = np.sqrt(3 if n == 1 else (2 * n + 1) / (2 * n))
            a = np.sqrt((4 * n * n - 1) / ((n - m) * (n + m)))
            b = np.sqrt(
                ((n - 1) ** 2 - m[:-1] ** 2)
                * (2 * n + 1)
                / ((n * n - m[:-1] ** 2) * (2 * n - 3))
            )
            with np.errstate(under="ignore"):
                work[..., -1] = diagonal * cosine * last[..., -1]
                work[..., :n] = sine * last * a
                work[..., : n - 1] -= older * b
                if axis is not None:
                    zonal = (
                        _SCALE * np.sqrt(2 * n + 1) * (1 - n * (n + 1) / 2 * distance)
                    )
                    work[..., 0] = np.where(
                        axis, zonal * sign if n % 2 else zonal, work[..., 0]
                    )
                older, last = last, work
                previous, current = current, work / _SCALE

        if gradient:
            with np.errstate(under="ignore"):
                north, east = _north(n, current), _east(n, previous)
            yield n, current, north, east
        else:
            yield n, current, None, None


def _endpoint_zonal(n, distance, sign):
    """Fourth-order endpoint polynomial with a bounded omitted tail."""
    # The j-th Taylor term about x=1 has ratio
    # -(n-j+1)(n+j) distance/(2 j²). Its absolute ratio is bounded
    # by t/j² with t=n(n+1)distance/2. At t<=1e-3 the omitted
    # j=5 tail is <= t^5/(5!)²/(1-t/36), below 7e-20.
    term = np.ones_like(distance)
    total = term.copy()
    for j in range(1, min(n, 4) + 1):
        term = term * (-(n - j + 1) * (n + j) / (2 * j * j)) * distance
        total += term
    return np.sqrt(2 * n + 1) * total * (sign if n % 2 else 1)


def _scaled_sum(a, ae, b, be, *, scaled=False):
    """Add two scaled terms, normalising products before exponent alignment."""
    a, shift = np.frexp(a)
    ae = ae + shift
    b, shift = np.frexp(b)
    be = be + shift
    common = np.where(a == 0, be, np.where(b == 0, ae, np.maximum(ae, be)))
    with np.errstate(under="ignore"):
        combined = np.ldexp(a, ae - common) + np.ldexp(b, be - common)
        if scaled:
            value, shift = np.frexp(combined)
            return value, common + shift
        return np.ldexp(combined, common)


def _scaled_north(n, p, exponent, *, scaled=False):
    left, right = np.zeros_like(p), np.zeros_like(p)
    le, re = np.zeros_like(exponent), np.zeros_like(exponent)
    if n:
        m = np.arange(n, dtype=np.int64)
        factor = 0.5 * np.sqrt((n - m) * (n + m + 1))
        factor[0] *= np.sqrt(2)
        left[..., :-1] = factor * p[..., 1:]
        le[..., :-1] = exponent[..., 1:]
        right[..., 1:] = -factor * p[..., :-1]
        re[..., 1:] = exponent[..., :-1]
    return _scaled_sum(left, le, right, re, scaled=scaled)


def _scaled_east(n, previous, exponent, *, scaled=False):
    shape = (*previous.shape[:-1], n + 1)
    left, right = np.zeros(shape), np.zeros(shape)
    le, re = np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.int64)
    if n:
        m = np.arange(1, n + 1)
        factor = 0.5 * np.sqrt((2 * n + 1) / (2 * n - 1))
        lower = factor * np.sqrt((n + m) * (n + m - 1))
        lower[0] *= np.sqrt(2)
        left[..., 1:] = lower * previous
        le[..., 1:] = exponent
        k = n - m[:-2]
        right[..., 1:-2] = factor * np.sqrt(k * (k - 1)) * previous[..., 2:]
        re[..., 1:-2] = exponent[..., 2:]
    return _scaled_sum(left, le, right, re, scaled=scaled)


def _extended_rows(degree, latitude, *, gradient, scaled=False):
    """Streamed rows with a binary exponent per site and order.

    The caller chooses the applicable degree limit.
    Each order carries two mantissas sharing an exponent. Near an axis
    the second state is a first difference, elsewhere the previous value.
    Derivative terms align adjacent-order exponents before summation;
    conversion to binary64 only affects the returned rows. No division
    by cosine is needed at the axis.
    """
    degree = _degree(degree)
    phi = _latitudes(latitude)
    sine = np.sin(phi)[..., None]
    cosine = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
    # For small colatitude the usual zonal recurrence has two nearly
    # coincident roots. Avoid subtracting nearly equal large values by
    # carrying the deviation from the exact endpoint ratio. Outside
    # this region 1 - |sin(phi)| exceeds 1/128, which limits the loss
    # of precision in forming this difference to about seven bits.
    polar = cosine[..., None] <= 0.125
    cm, ce = np.frexp(cosine)
    distance = cosine**2 / (1 + abs(sine[..., 0]))
    sign = np.sign(sine)
    last = np.full((*phi.shape, 1), 0.5)
    le = np.ones(last.shape, dtype=np.int64)
    state = np.zeros_like(last)
    previous = np.empty((*phi.shape, 0))
    previous_exponent = np.empty(previous.shape, dtype=np.int64)
    current = np.ones_like(last)
    with np.errstate(under="ignore"):
        for n in range(degree + 1):
            if n:
                m = np.arange(n, dtype=np.int64)
                a = np.sqrt((4 * n * n - 1) / ((n - m) * (n + m)))
                b = np.sqrt(
                    ((n - 1) ** 2 - m**2) * (2 * n + 1) / ((n * n - m**2) * (2 * n - 3))
                )
                diag = np.sqrt(3 if n == 1 else (2 * n + 1) / (2 * n))
                work = np.empty((*phi.shape, n + 1))
                exponent = np.empty(work.shape, dtype=np.int64)
                # Sectorial seed: multiply mantissas before adding exponents.
                work[..., n], adj = np.frexp(diag * cm * last[..., -1])
                exponent[..., n] = ce + le[..., -1] + adj
                # For s = sign(sin(phi)), let R_n be the limiting ratio
                # |P_nm/P_(n-1,m)| as |sin(phi)| tends to 1. Substituting
                # D_n = P_nm - s R_n P_(n-1,m) in the recurrence gives
                # D_n = s (b_n/R_(n-1) D_(n-1) - a_n distance P_(n-1,m)).
                # The coefficient of D_(n-1) vanishes at n = m + 1.
                ratio = np.sqrt((2 * n + 1) * (n + m) / ((2 * n - 1) * (n - m)))
                carried = ratio * ((n - m - 1) / (n + m))
                delta = sign * (carried * state - (a * last) * distance[..., None])
                value = np.where(
                    polar, sign * ratio * last + delta, (a * last) * sine - b * state
                )
                other = np.where(polar, delta, last)
                _, adj = np.frexp(np.maximum(abs(value), abs(other)))
                work[..., :n] = np.ldexp(value, -adj)
                exponent[..., :n] = le + adj
                state = np.empty_like(work)
                state[..., :n] = np.ldexp(other, -adj)
                state[..., n] = 0.0
                near = n * (n + 1) / 2 * distance <= 1e-3
                if np.any(near):
                    p = _endpoint_zonal(n, distance, sign[..., 0])
                    work[..., 0] = np.where(
                        near, np.ldexp(p, -exponent[..., 0]), work[..., 0]
                    )
                previous, previous_exponent = last, le
                last, le = work, exponent
                if not scaled:
                    current = np.ldexp(work, exponent)
            if gradient:
                yield (
                    n,
                    (last, le) if scaled else current,
                    _scaled_north(n, last, le, scaled=scaled),
                    _scaled_east(n, previous, previous_exponent, scaled=scaled),
                )
            else:
                yield n, (last, le) if scaled else current, None, None


def associated_legendre(degree, latitude):
    r"""Evaluate fully normalised real Legendre functions and polar limits.

    Parameters
    ----------
    degree : int
        Highest degree and order, from 0 to 2190. Higher degrees
        can lose significant orders with fixed binary scaling.
    latitude : array_like
        Geocentric latitudes in radians in [-pi/2, pi/2].

    Returns
    -------
    LegendreTerms
        Each array has shape (*latitude.shape, harmonic_size(degree)).
        In degree-major order the entries are :math:`P_{nm}(\sin\phi)`,
        :math:`\partial P_{nm}/\partial\phi` per radian and
        :math:`m P_{nm}/\cos\phi`. Multiply the last by the longitude
        quadrature (S cos mλ - C sin mλ) to form the east derivative on
        the unit sphere. The limiting horizontal terms at either pole
        depend only on order one and the chosen meridian.

    Notes
    -----
    The basis uses 4 pi normalisation without Condon-Shortley phase.
    Apply the degree recurrence (NIST DLMF 14.10.3) to scaled functions.
    Adjacent orders supply the two derivatives without division by a
    vanishing cosine. For the scaling problem see Holmes and Featherstone
    (2002), doi:10.1007/s00190-002-0216-2.

    Examples
    --------
    >>> import numpy as np
    >>> from thegeodesy.numerics import associated_legendre
    >>> terms = associated_legendre(1, np.pi/2)
    >>> bool(np.allclose(terms.east, [0, 0, np.sqrt(3)]))
    True
    """
    degree, phi = _band(degree), _latitudes(latitude)
    result = LegendreTerms(
        *(np.empty((*phi.shape, harmonic_size(degree))) for _ in range(3))
    )
    start = 0
    for n, p, north, east in _rows(degree, phi, gradient=True):
        stop = start + n + 1
        for vector, row in zip(result, (p, north, east), strict=True):
            vector[..., start:stop] = row
        start = stop
    return result
