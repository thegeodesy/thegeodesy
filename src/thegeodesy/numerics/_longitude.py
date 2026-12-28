"""Fourier orders on global longitude circles."""

# Zonal Clenshaw recurrence adapted from gMeterPy's ocean-loading synthesis.
# Copyright (c) 2019-2026 gMeterPy. Distributed under the MIT licence (LICENSE).

import numpy as np
from scipy.fft import irfft

from ._coefficients import _check_input, _real
from ._legendre import _latitudes


def longitude_count(longitude):
    """Count distinct meridians in an eastward regular global vector.

    Supply radians with a free starting meridian and optional repeated
    endpoint. Values must lie within 1e-12 radians of the uniform grid.
    A single meridian is valid for an order-zero series.
    """
    lon = _real(longitude)
    if lon.ndim != 1 or not lon.size:
        raise ValueError("Expected a non-empty longitude vector")
    offset = lon - lon[0]
    count = lon.size - int(abs(offset[-1] - 2 * np.pi) <= 1e-12)
    ideal = 2 * np.pi / count * np.arange(lon.size)
    if np.any(abs(offset - ideal) > 1e-12):
        raise ValueError("Expected equally spaced eastward global longitudes")
    return count


def longitude_synthesis(orders, longitude, *, origin=0.0):
    r"""Synthesise a real Fourier series on a regular longitude circle.

    Parameters
    ----------
    orders : array_like
        Non-negative Fourier orders along the last axis. The mean must
        be real. For m > 0 supply (C_m - i S_m)/2 for cosine and sine
        amplitudes C_m and S_m. Negative orders are complex conjugates.
    longitude : array_like
        East longitudes in radians as for :func:`longitude_count`.
        Require at least 2L+1 distinct samples for maximum order L.
    origin : float, optional
        Reference meridian in radians, default Greenwich.

    Returns
    -------
    numpy.ndarray
        Real values with the last axis replaced by the longitude axis,
        in the input units. The inverse FFT evaluates
        :math:`\sum_{m=-L}^L F_m e^{im(\lambda-\lambda_0)}`.
        A repeated endpoint is copied exactly and receives no weighting.
    """
    lon, origin = _real(longitude), _real(origin)
    count = longitude_count(lon)
    _check_input(orders)
    values = np.asarray(orders)
    if values.dtype.kind not in "fiuc" or values.ndim == 0 or not values.shape[-1]:
        raise ValueError("Expected numerical Fourier orders along the final axis")
    if origin.ndim or not np.all(np.isfinite(values)) or np.any(values[..., 0].imag):
        raise ValueError("Require scalar origin, finite orders and real order zero")
    if 2 * values.shape[-1] - 1 > count:
        raise ValueError("Too few distinct meridians for both quadratures")
    phase = np.exp(1j * np.arange(values.shape[-1]) * (lon[0] - origin))
    result = irfft(values * phase, n=count, norm="forward")
    if not np.isfinite(result).all():
        raise FloatingPointError("Longitude series exceeds floating-point range")
    if count == lon.size:
        return result
    return np.concatenate((result, result[..., :1]), axis=-1)


def zonal_orders(latitude, centre, coefficients):
    r"""Expand an isotropic Legendre series into longitude orders.

    Parameters
    ----------
    latitude : array_like
        A vector of geocentric latitudes in radians in [-pi/2, pi/2].
        Process latitude strips to limit memory on large grids.
    centre : float
        Geocentric latitude of the kernel centre, in radians.
    coefficients : array_like
        Finite real multipliers of ordinary Legendre polynomials, starting
        at degree zero. Include any required factors such as (2n+1).

    Returns
    -------
    numpy.ndarray
        Real orders of shape (latitude.size, coefficients.size) in the
        coefficient units. Use :func:`longitude_synthesis` with the centre
        longitude as origin. No cell areas are applied.

    Notes
    -----
    Sum :math:`\sum_n c_n P_n(a+2b\cos\Delta\lambda)` with
    :math:`a=\sin\phi\sin\phi_0` and
    :math:`2b=\cos\phi\cos\phi_0`. Apply Clenshaw summation to
    the Legendre recurrence (NIST DLMF 14.10.3). Multiplication by the
    cosine couples only adjacent Fourier orders. Storage is linear in
    the degree per latitude.

    Examples
    --------
    >>> from thegeodesy.numerics import zonal_orders
    >>> zonal_orders([0.0], 0.0, [1.0, 2.0]).tolist()
    [[1.0, 1.0]]
    """
    phi, pole, c = _latitudes(latitude), _latitudes(centre), _real(coefficients)
    if phi.ndim != 1 or pole.ndim or c.ndim != 1 or not c.size:
        raise ValueError(
            "Expected latitude vector, scalar centre and coefficient vector"
        )

    a = np.sin(pole) * np.sin(phi)
    b = 0.5 * np.cos(pole) * np.cos(phi)
    b[(abs(phi) == np.pi / 2) | (abs(pole) == np.pi / 2)] = 0.0
    shape = (c.size, phi.size)
    following, older = np.zeros(shape), np.zeros(shape)
    adjacent = np.empty(shape)
    following[0] = c[-1]

    for n in range(c.size - 2, -1, -1):
        width = c.size - n
        active = slice(0, width)
        # The two neighbours of m=0 coincide by even symmetry.
        adjacent[1:width] = following[: width - 1]
        adjacent[0] = following[1]
        adjacent[: width - 1] += following[1:width]
        adjacent[active] *= b
        adjacent[active] += following[active] * a
        older[active] *= -(n + 1) / (n + 2)
        older[active] += (2 * n + 1) / (n + 1) * adjacent[active]
        older[0] += c[n]
        older, following = following, older
    if not np.isfinite(following).all():
        raise FloatingPointError("Zonal series exceeds floating-point range")
    return following.T
