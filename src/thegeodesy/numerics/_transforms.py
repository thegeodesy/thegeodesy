"""Quadrature and real adjoints on complete spheres and paired sites."""

from typing import NamedTuple

import numpy as np
from scipy.special import roots_legendre

from ._coefficients import Harmonics, _check_input, _degree, _real, harmonic_size
from ._legendre import _band, _latitudes, _rows, _scalar_band
from ._longitude import (
    _longitude_projections,
    _sampling_count,
    longitude_count,
    longitude_synthesis,
)
from ._scalar_adjoint import _scalar_adjoint
from ._synthesis import AngularField, _blocks, _sites


class Quadrature(NamedTuple):
    """South-to-north latitudes, east longitudes and normalised ring weights."""

    latitude: np.ndarray
    longitude: np.ndarray
    weights: np.ndarray


def gauss_legendre_grid(degree, *, origin=0.0):
    """Construct a complete grid for real harmonic analysis through degree L.

    Parameters
    ----------
    degree : int
        Band limit L between 0 and 2190.
    origin : float, optional
        East longitude of the first meridian in radians. Defaults to zero.

    Returns
    -------
    Quadrature
        L+1 geocentric latitudes and 2L+1 distinct longitudes in radians.
        Ring weights integrate the longitude means over the sphere divided
        by 4 pi. The Gauss-Legendre nodes in sine of latitude integrate
        polynomials through degree 2L+1 exactly (NIST DLMF 3.5(v)).
    """
    degree = _band(degree)
    start = _real(origin)
    if start.ndim:
        raise ValueError("Expected a scalar origin")
    nodes, weights = roots_legendre(degree + 1)
    count = 2 * degree + 1
    lon = start + np.arange(count) * (2 * np.pi / count)
    longitude_count(lon)
    return Quadrature(np.arcsin(nodes), lon, weights / 2)


def _grid(degree, latitude, longitude, block_size, *, sample_count=None):
    phi, lam = _latitudes(latitude), _real(longitude)
    if phi.ndim != 1 or not _degree(block_size):
        raise ValueError("Expected a latitude vector and positive block size")
    count = _sampling_count(lam, sample_count)
    minimum = 2 * _band(degree) + 1
    if sample_count is None and count < minimum:
        raise ValueError("Insufficient longitude samples")
    return phi, lam, count


def _strips(phi, block_size):
    for first in range(0, len(phi), int(block_size)):
        yield slice(first, first + int(block_size))


def _weighted_orders(p, c, s, weight, exponent=None):
    """Combine the degree basis, multiplier and optionally scaled projections."""
    if exponent is None:
        try:
            with np.errstate(over="raise", under="raise"):
                weighted = p * weight
        except FloatingPointError:
            exponent = 0
        else:
            return weighted * (c - 1j * s)

    # Restore the binary scale only after combining all three mantissas.
    pm, pe = np.frexp(p)
    wm, we = np.frexp(weight)

    def component(values):
        m, e = np.frexp(values)
        with np.errstate(over="raise", under="ignore"):
            return np.ldexp(pm * wm * m, pe + we + e + exponent)

    return component(c) - 1j * component(s)


def _ring_weights(degree_weights, degree, size):
    if degree_weights is None:
        return None
    _check_input(degree_weights)
    weights = np.asarray(degree_weights)
    if weights.shape not in {(degree + 1,), (size, degree + 1)}:
        raise ValueError("Expected degree weights for all rings or one per ring")
    return _real(weights) if weights.ndim == 1 else weights


def grid_synthesis(
    field, latitude, longitude, *, degree_weights=None, block_size=64, sample_count=None
):
    """Evaluate a band-limited field on regular longitude circles or aligned crops.

    Parameters
    ----------
    field : Harmonics
        Real coefficients through degree 2190.
    latitude, longitude : array_like
        Vectors of geocentric latitude and east longitude in radians.
        Rows may repeat. Longitudes follow :func:`longitude_count` and
        must resolve the highest order in both quadratures unless sample_count
        is supplied.
    degree_weights : array_like, optional
        Finite multipliers for degrees 0 to L. Supply shape (L+1,) or
        (latitude.size, L+1) for independent multipliers per ring.
        Defaults to unity.
    block_size : int, optional
        Maximum simultaneous latitude rows, default 64.
    sample_count : int, optional
        Explicit full-circle node count as in :func:`longitude_synthesis`.
        Allows underresolved nodes and aligned crops, without changing
        per-ring degree weights. Analysis keeps its resolved grid requirement.

    Returns
    -------
    numpy.ndarray
        Field values in coefficient units times degree weights, with latitude
        along rows and longitude along columns. No integration weights are
        applied.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics, grid_synthesis
    >>> grid_synthesis(Harmonics([2], [0]), [0, 1], [0],
    ...                degree_weights=[[1], [3]]).tolist()
    [[2.0], [6.0]]
    """
    if not isinstance(field, Harmonics):
        raise TypeError("Expected Harmonics")
    phi, lam, _ = _grid(
        field.degree, latitude, longitude, block_size, sample_count=sample_count
    )
    weights = _ring_weights(degree_weights, field.degree, phi.size)
    result = np.empty((phi.size, lam.size))
    for part in _strips(phi, block_size):
        orders = np.zeros((phi[part].size, field.degree + 1), dtype=complex)
        w = weights
        if w is not None and w.ndim == 2:
            w = _real(w[part])
        offset = 0
        for n, p, _, _ in _rows(field.degree, phi[part], gradient=False):
            end = offset + n + 1
            c, s = field.cosine[offset:end], field.sine[offset:end]
            if w is None:
                orders[:, : n + 1] += p * (c - 1j * s)
            else:
                orders[:, : n + 1] += _weighted_orders(p, c, s, w[..., n, None])
            offset = end
        orders[:, 1:] *= 0.5
        result[part] = longitude_synthesis(orders, lam, sample_count=sample_count)
    return result


def _samples(data, shape):
    samples = _real(data)
    if samples.shape != shape:
        raise ValueError("Sample shape does not match the coordinates")
    return samples


def grid_adjoint(
    values,
    degree,
    latitude,
    longitude,
    *,
    degree_weights=None,
    block_size=64,
    sample_count=None,
):
    """Apply the Euclidean transpose of :func:`grid_synthesis`.

    Parameters
    ----------
    values : array_like
        Finite real samples with one row per latitude and one column per
        longitude. Both endpoints on a repeated meridian contribute.
    degree : int
        Maximum output degree from 0 to 2190.
    latitude, longitude : array_like
        Geocentric latitudes and east longitudes in radians, as for
        :func:`grid_synthesis`.
    degree_weights : array_like, optional
        Degree multipliers of shape (degree+1,) or (latitude.size, degree+1).
        Supply the same multipliers as in synthesis. Defaults to unity.
    block_size : int, optional
        Maximum simultaneous latitude rows, default 64.
    sample_count : int, optional
        Full-circle node count for a coarse ring or an aligned crop.
        Defaults to requiring a complete resolved grid.

    Returns
    -------
    Harmonics
        Coefficient responses in sample units times the degree multipliers.
        This transpose applies no quadrature weights.

    Examples
    --------
    >>> grid_adjoint([[2, 3]], 0, [0], [0, 2*np.pi],
    ...              degree_weights=[2], sample_count=1).cosine.tolist()
    [10.0]
    """
    degree = _band(degree)
    phi, lam, count = _grid(
        degree, latitude, longitude, block_size, sample_count=sample_count
    )
    data = _samples(values, (len(phi), len(lam)))
    weights = _ring_weights(degree_weights, degree, phi.size)
    c, s = np.zeros((2, harmonic_size(degree)))
    for part in _strips(phi, block_size):
        samples = data[part]
        w = weights
        exponent = None
        if w is not None:
            if w.ndim == 2:
                w = _real(w[part])
            # Leave room for a sum of all samples and complex phase products.
            # Scale extreme rings independently before the projection. A
            # compensating degree multiplier may make the final value finite.
            peak = np.maximum(samples.max(axis=1), -samples.min(axis=1))
            power = np.frexp(peak[:, None])[1]
            high = np.finfo(float).maxexp - lam.size.bit_length() - 2
            low = np.finfo(float).minexp + np.finfo(float).nmant
            shift = power - np.clip(power, low, high)
            if np.any(shift):
                exponent = shift
                with np.errstate(under="ignore"):
                    samples = np.ldexp(samples, -exponent)
        projections = _longitude_projections(samples, degree, lam, 0.0, count)
        offset = 0
        for n, p, _, _ in _rows(degree, phi[part], gradient=False):
            end = offset + n + 1
            proj = projections[:, : n + 1]
            terms = (
                p * proj
                if w is None
                else _weighted_orders(
                    p, proj.real, -proj.imag, w[..., n, None], exponent
                )
            ).sum(axis=0)
            c[offset:end] += terms.real
            s[offset:end] += terms.imag
            offset = end
    return Harmonics(c, s)


def _quadrature(degree, latitude, longitude, block_size):
    phi, lam, count = _grid(degree, latitude, longitude, block_size)
    if phi.size < degree + 1 or count != lam.size:
        raise ValueError("Require at least L+1 rings and distinct meridians")
    x, w = roots_legendre(phi.size)
    if np.allclose(phi, np.arcsin(x), atol=1e-13, rtol=0):
        return w[:, None] / (2 * count)
    if np.allclose(phi, np.arcsin(x[::-1]), atol=1e-13, rtol=0):
        return w[::-1, None] / (2 * count)
    raise ValueError("Expected ordered Gauss-Legendre latitudes")


def analysis(values, degree, latitude, longitude, *, block_size=64):
    r"""Project complete Gauss-Legendre grid samples onto a real basis.

    Parameters
    ----------
    values : array_like
        Finite, unmasked real samples in latitude rows and longitude columns.
    degree : int
        Maximum output degree L from 0 to 2190.
    latitude, longitude : array_like
        Ordered Gauss-Legendre latitudes (either direction) and distinct,
        equally spaced east longitudes in radians. Require at least L+1
        rings and 2L+1 meridians.
    block_size : int, optional
        Maximum simultaneous latitude rows, default 64.

    Returns
    -------
    Harmonics
        Coefficients in sample units. For synthesis matrix A and diagonal
        normalised area weights W, compute :math:`A^T W y`. Recovery is
        exact up to rounding for a field band-limited to L. Higher
        frequencies may alias. No missing values are estimated.

    Examples
    --------
    >>> from thegeodesy.numerics import analysis, gauss_legendre_grid
    >>> grid = gauss_legendre_grid(0)
    >>> analysis([[3.0]], 0, grid.latitude, grid.longitude).cosine.tolist()
    [3.0]
    """
    weights = _quadrature(_band(degree), latitude, longitude, block_size)
    samples = _samples(values, (len(latitude), len(longitude)))
    return grid_adjoint(
        samples * weights, degree, latitude, longitude, block_size=block_size
    )


def analysis_adjoint(field, latitude, longitude, *, block_size=64):
    """Return the Euclidean transpose of :func:`analysis` on a complete grid.

    Supply :class:`Harmonics` and the same grid as for analysis.
    The output is the array from :func:`grid_synthesis` multiplied
    by normalised cell weights, in coefficient units.
    """
    if not isinstance(field, Harmonics):
        raise TypeError("Expected Harmonics")
    weights = _quadrature(field.degree, latitude, longitude, block_size)
    return weights * grid_synthesis(field, latitude, longitude, block_size=block_size)


def synthesis_adjoint(
    values,
    degree,
    latitude,
    longitude,
    *,
    degree_weights=None,
    block_size=64,
    extended_degree=False,
):
    """Apply the Euclidean transpose of :func:`synthesis` at paired sites.

    Supply real samples matching the site shape, target degree, and the
    same coordinates, multipliers and block size as for synthesis. Pass
    an :class:`AngularField` to include both derivative channels.
    The output :class:`Harmonics` sums the contributions of all sites
    and channels, including repeated sites, with no area weighting.
    Inputs are numerical magnitudes in mutually consistent units.

    Parameters
    ----------
    values : array_like or AngularField
        Real unmasked paired samples. AngularField contains value, north
        and east derivative samples.
    degree : int
        Maximum output degree, from 0 to 2190 by default.
    latitude, longitude : array_like
        Geocentric latitude and east longitude in radians, as for synthesis.
    degree_weights : array_like, optional
        The same degree multipliers as in synthesis, if any.
    block_size : int, optional
        Positive maximum number of simultaneous sites, default 64.
    extended_degree : bool, optional
        Explicitly opt in to the unweighted scalar transpose through
        degree 3660. Default False retains the 2190 limit. Degree
        multipliers and AngularField inputs are not supported in this mode.

    Returns
    -------
    Harmonics
        Coefficient responses in sample units times the supplied multipliers,
        with the derivative samples expressed in compatible units.
        Order-zero sine responses are exactly zero.

    Raises
    ------
    TypeError, ValueError
        For invalid shapes, flags, coordinates or unsupported modes or degrees.
    FloatingPointError
        If an extended scalar response overflows during evaluation.

    Notes
    -----
    The extended transpose streams binary-scaled angular rows, combining
    the sample and longitude factors before restoring the exponent. The
    site and block sums use ordinary binary64 precision. An unrepresentable
    intermediate term or sum raises FloatingPointError. The summation
    cannot recover from overflow. No physical or grid limits are changed.

    Examples
    --------
    >>> synthesis_adjoint([2., -1.], 0, [0., 0.], 0.,
    ...                   extended_degree=True).cosine.tolist()
    [1.0]
    """
    if type(extended_degree) is not bool:
        raise TypeError("Expected a boolean extended_degree flag")
    gradient = isinstance(values, AngularField)
    if extended_degree and (gradient or degree_weights is not None):
        raise ValueError("Extended degree requires unweighted scalar adjoint")
    degree = (_scalar_band if extended_degree else _band)(degree)
    phi, lam = _sites(latitude, longitude)
    if extended_degree:
        return _scalar_adjoint(
            _samples(values, phi.shape), degree, phi, lam, block_size
        )
    inputs = values if gradient else (values,)
    channels = [_samples(x, phi.shape) for x in inputs]
    c, s = np.zeros((2, harmonic_size(degree)))
    for part, lat, a, b, w in _blocks(degree, phi, lam, degree_weights, block_size):
        y = [v.flat[part][:, None] for v in channels]
        offset = 0
        for n, p, d, e in _rows(degree, lat, gradient=gradient):
            end = offset + n + 1
            alpha = p * y[0]
            if gradient:
                alpha += d * y[1]
            ct, st = alpha * a[:, : n + 1], alpha * b[:, : n + 1]
            if gradient:
                ct -= e * y[2] * b[:, : n + 1]
                st += e * y[2] * a[:, : n + 1]
            if w is not None:
                ct *= w[..., n, None]
                st *= w[..., n, None]
            c[offset:end] += ct.sum(axis=0)
            s[offset:end] += st.sum(axis=0)
            offset = end
    return Harmonics(c, s)
