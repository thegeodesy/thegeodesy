"""Point synthesis of real spherical harmonics."""

from typing import NamedTuple

import numpy as np

from ._coefficients import Harmonics, _check_input, _degree, _real
from ._legendre import _band, _latitudes, _rows


class AngularField(NamedTuple):
    """Series value and derivatives along north and east unit-sphere arcs."""

    value: np.ndarray
    north: np.ndarray
    east: np.ndarray


def _sites(latitude, longitude):
    phi, lam = _latitudes(latitude), _real(longitude)
    if not lam.size or (phi.ndim and lam.ndim and phi.shape != lam.shape):
        raise ValueError("Supply matching site shapes or a scalar coordinate")
    return np.broadcast_arrays(phi, lam)


def _blocks(degree, phi, lam, weights, block_size):
    block_size = _degree(block_size)
    if not block_size:
        raise ValueError("Block size must be positive")
    m = np.arange(_band(degree) + 1)
    if weights is not None:
        _check_input(weights)
        weights = np.asarray(weights)
        if weights.shape not in {(degree + 1,), (*phi.shape, degree + 1)}:
            raise ValueError("Expected degree weights for all sites or one per site")
    for start in range(0, phi.size, block_size):
        part = slice(start, start + block_size)
        angles = lam.flat[part][:, None] * m
        if not np.all(np.isfinite(angles)):
            raise FloatingPointError("Longitude multiples exceed floating-point range")
        block = None
        if weights is not None:
            if weights.ndim == 1:
                block = _real(weights)
            else:
                # A reshape of a transposed batch can copy the entire input.
                indices = np.unravel_index(
                    np.arange(start, start + len(angles)), phi.shape
                )
                block = _real(weights[indices])
        yield (
            part,
            phi.flat[part],
            np.cos(angles),
            np.sin(angles),
            block,
        )


def _series(field, lat, cos, sin, weights, gradient):
    # Retain degree sums for pairwise reduction, never a site-by-coefficient
    # matrix. The final axis is contiguous even for a one-site block.
    totals = np.empty((3 if gradient else 1, lat.size, field.degree + 1))
    start = 0
    for n, p, d, e in _rows(field.degree, lat, gradient=gradient):
        stop = start + n + 1
        c, s = field.cosine[start:stop], field.sine[start:stop]
        a, b = cos[:, : n + 1], sin[:, : n + 1]
        aligned = c * a + s * b
        totals[0, :, n] = np.sum(p * aligned, axis=1)
        if gradient:
            totals[1, :, n] = np.sum(d * aligned, axis=1)
            totals[2, :, n] = np.sum(e * (s * a - c * b), axis=1)
        start = stop
    if weights is not None:
        totals *= weights
    return totals.sum(axis=-1)


def synthesis(
    field, latitude, longitude, *, degree_weights=None, gradient=False, block_size=64
):
    r"""Evaluate a real spherical harmonic series at ordered, paired sites.

    Parameters
    ----------
    field : Harmonics
        Fully normalised coefficients without Condon-Shortley phase,
        through degree 2190.
    latitude, longitude : array_like
        Geocentric latitude in [-pi/2, pi/2] and east longitude in
        radians. Supply matching non-empty shapes or a scalar coordinate.
        To form a mesh, pair the coordinates explicitly before calling.
    degree_weights : array_like, optional
        Finite degree multipliers from 0 to L. Supply one vector or
        one per site with shape (*site_shape, L+1). Defaults to unity.
    gradient : bool, optional
        Also evaluate derivatives along unit-sphere arcs. These hold
        the supplied weights fixed, even for site-dependent weights.
    block_size : int, optional
        Positive maximum simultaneous sites, default 64. Working arrays
        grow linearly in degree per site in the block.

    Returns
    -------
    numpy.ndarray or AngularField
        The field in the units of coefficients times weights. If requested,
        also return derivatives per radian towards geocentric north and
        east in the supplied meridian, including the limits at the poles.
        Each array preserves the paired shape, order and repetitions.

    Notes
    -----
    Sum :math:`w_n P_{nm}(\sin\phi)(C_{nm}\cos m\lambda+
    S_{nm}\sin m\lambda)` over degrees and orders. See
    :func:`associated_legendre` for the angular factors.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics, synthesis
    >>> model = Harmonics([2], [0])
    >>> synthesis(model, [0.1, 0.1], 0, degree_weights=[[1], [2]]).tolist()
    [2.0, 4.0]
    """
    if not isinstance(field, Harmonics) or not isinstance(gradient, bool):
        raise TypeError("Expected Harmonics and a boolean gradient flag")
    phi, lam = _sites(latitude, longitude)
    out = np.empty((3 if gradient else 1, phi.size))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, lat, cos, sin, weights in _blocks(
            field.degree, phi, lam, degree_weights, block_size
        ):
            out[:, part] = _series(field, lat, cos, sin, weights, gradient)
    if gradient:
        return AngularField(*(v.reshape(phi.shape) for v in out))
    return out[0].reshape(phi.shape)
