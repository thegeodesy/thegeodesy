"""Fourier orders on global longitude circles."""

# Zonal Clenshaw recurrence adapted from gMeterPy's ocean-loading synthesis.
# Copyright (c) 2019-2026 gMeterPy. Distributed under the MIT licence (LICENSE).

import numpy as np
from scipy.fft import irfft, rfft

from ._coefficients import _check_input, _degree, _real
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


def _sampling_count(lon, sample_count):
    if sample_count is None:
        return longitude_count(lon)
    count = _degree(sample_count)
    if not count or lon.ndim != 1 or not 0 < lon.size <= count + 1:
        raise ValueError("Expected a positive ring count and non-empty aligned crop")
    if count > np.iinfo(np.intp).max or np.any(np.diff(lon) <= 0):
        raise ValueError("Expected a representable count and increasing meridians")
    ideal = 2 * np.pi / count * np.arange(lon.size)
    if np.any(abs((lon - lon[0]) - ideal) > 1e-12):
        raise ValueError("Expected eastward nodes aligned with the sampling count")
    return count


def _direct_sampling(count, minimum, size):
    return count > 4 * max(minimum, size)


def _longitude_projections(samples, degree, lon, origin, count):
    """Unscaled sums of samples times positive complex phase."""
    minimum = 2 * degree + 1
    orders = np.arange(degree + 1)
    if _direct_sampling(count, minimum, lon.size):
        result = np.zeros((*samples.shape[:-1], degree + 1), dtype=complex)
        for j, angle in enumerate(lon):
            result += samples[..., j, None] * np.exp(1j * orders * (angle - origin))
        return result
    stride = (minimum + count - 1) // count
    # Transpose crop and decimation by zero insertion; transpose seam
    # duplication by adding its contribution to the first meridian.
    fine = np.zeros((*samples.shape[:-1], count * stride))
    length = min(count, lon.size)
    fine[..., : length * stride : stride] = samples[..., :length]
    if lon.size > count:
        fine[..., 0] += samples[..., -1]
    return rfft(fine, axis=-1)[..., : degree + 1].conj() * np.exp(
        1j * orders * (lon[0] - origin)
    )


def longitude_adjoint(values, degree, longitude, *, origin=0.0, sample_count=None):
    r"""Transpose real longitude synthesis in the Euclidean inner product.

    Parameters
    ----------
    values : array_like
        Finite real samples on the final axis, matching the longitude vector.
    degree : int
        Maximum Fourier order, non-negative.
    longitude : array_like
        East longitudes in radians as for :func:`longitude_synthesis`.
    origin : float, optional
        Reference meridian in radians, default Greenwich.
    sample_count : int, optional
        Explicit full-circle node count for coarse sampling and aligned
        crops. Defaults to requiring a complete resolved ring.

    Returns
    -------
    numpy.ndarray
        Complex coefficient responses. The inner product with Fourier
        coefficients F is Re(sum(conj(adjoint)*F)); order zero is real.
        Positive orders carry the factor two in real synthesis. No
        quadrature weights, normalisation for inversion, or restoration
        of unresolved frequencies are implied.

    Examples
    --------
    >>> longitude_adjoint([3], 0, [0]).tolist()
    [(3+0j)]
    """
    lon, start = _real(longitude), _real(origin)
    count = _sampling_count(lon, sample_count)
    degree = _degree(degree)
    if start.ndim:
        raise ValueError("Expected a scalar origin")
    if sample_count is None and count < 2 * degree + 1:
        raise ValueError("Too few distinct meridians for both quadratures")
    samples = _real(values)
    if samples.ndim == 0 or samples.shape[-1] != lon.size:
        raise ValueError("Sample shape does not match longitude")
    result = _longitude_projections(samples, degree, lon, start, count).conj()
    result[..., 0] = result[..., 0].real
    result[..., 1:] *= 2
    if not np.isfinite(result).all():
        raise FloatingPointError("Longitude adjoint exceeds floating-point range")
    return result


def longitude_synthesis(orders, longitude, *, origin=0.0, sample_count=None):
    r"""Synthesise a real Fourier series on a regular longitude circle.

    Parameters
    ----------
    orders : array_like
        Non-negative Fourier orders along the last axis. The mean must
        be real. For m > 0 supply (C_m - i S_m)/2 for cosine and sine
        amplitudes C_m and S_m. Negative orders are complex conjugates.
    longitude : array_like
        East longitudes in radians as for :func:`longitude_count`.
        Require at least 2L+1 distinct samples for maximum order L unless
        sample_count is supplied.
    origin : float, optional
        Reference meridian in radians, default Greenwich.
    sample_count : int, optional
        Explicit number N of distinct nodes on the full output circle.
        Supply an eastward contiguous crop with spacing 2 pi/N, starting
        at any meridian, or the complete circle with optional repeated
        endpoint. Evaluate on the smallest resolved multiple of N, then
        take every qth node, q = ceil((2L+1)/N). Short crops of highly
        oversampled circles use direct Fourier sums to bound workspace.
        High orders can alias in the returned samples. None keeps the
        original complete resolved circle requirement.

    Returns
    -------
    numpy.ndarray
        Real values with the last axis replaced by the longitude axis,
        in the input units. The inverse FFT evaluates
        :math:`\sum_{m=-L}^L F_m e^{im(\lambda-\lambda_0)}`.
        A repeated endpoint is copied exactly and receives no weighting.

    Examples
    --------
    >>> np.round(longitude_synthesis([0, 0, 0.5], [0, np.pi],
    ...                     sample_count=2), 14).tolist()
    [1.0, 1.0]
    """
    lon, origin = _real(longitude), _real(origin)
    count = _sampling_count(lon, sample_count)
    _check_input(orders)
    values = np.asarray(orders)
    if values.dtype.kind not in "fiuc" or values.ndim == 0 or not values.shape[-1]:
        raise ValueError("Expected numerical Fourier orders along the final axis")
    if origin.ndim or not np.all(np.isfinite(values)) or np.any(values[..., 0].imag):
        raise ValueError("Require scalar origin, finite orders and real order zero")
    minimum = 2 * values.shape[-1] - 1
    if sample_count is None and minimum > count:
        raise ValueError("Too few distinct meridians for both quadratures")
    # Avoid a full-circle allocation for a small crop of a fine grid.
    # Otherwise the transform length is bounded by a small multiple of
    # the input order count and the requested output length.
    if _direct_sampling(count, minimum, lon.size):
        result = np.empty(
            values.shape[:-1] + lon.shape, dtype=np.result_type(values.real, float)
        )
        orders = np.arange(1, values.shape[-1])
        for j, angle in enumerate(lon):
            phase = np.exp(1j * orders * (angle - origin))
            result[..., j] = values[..., 0].real + 2 * np.sum(
                (values[..., 1:] * phase).real, axis=-1
            )
        if not np.isfinite(result).all():
            raise FloatingPointError("Longitude series exceeds floating-point range")
        return result

    stride = (minimum + count - 1) // count
    phase = np.exp(1j * np.arange(values.shape[-1]) * (lon[0] - origin))
    result = irfft(values * phase, n=count * stride, norm="forward")[..., ::stride]
    if not np.isfinite(result).all():
        raise FloatingPointError("Longitude series exceeds floating-point range")
    if lon.size <= count:
        if lon.size == count and stride == 1:
            return result
        return result[..., : lon.size].copy()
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
