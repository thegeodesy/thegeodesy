"""Point synthesis of real spherical harmonics."""

from typing import NamedTuple

import numpy as np

from ._coefficients import Harmonics, _check_input, _degree, _real
from ._legendre import (
    _band,
    _extended_rows,
    _latitudes,
    _rows,
    _scalar_band,
    _scaled_sum,
)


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


def _longitude_factors(lam, order=1):
    angles = lam * order
    if not np.all(np.isfinite(angles)):
        raise FloatingPointError("Longitude multiples exceed floating-point range")
    cosine, sine = np.cos(angles), np.sin(angles)
    # At the Cartesian axes an exactly transverse coefficient error has
    # zero radial response. Avoid sin(pi) residuals for every order.
    # Test exact quadrants in the conventional longitude range only.
    q = np.rint(lam / (np.pi / 2))
    axis = (abs(q) <= 4) & (lam == q * (np.pi / 2))
    if np.any(axis):
        quadrant = (np.where(axis, q, 0).astype(int) * order) % 4
        cosine = np.where(axis, np.array([1.0, 0.0, -1.0, 0.0])[quadrant], cosine)
        sine = np.where(axis, np.array([0.0, 1.0, 0.0, -1.0])[quadrant], sine)
    return cosine, sine


def _blocks(degree, phi, lam, weights, block_size, *, extended_degree=False):
    block_size = _degree(block_size)
    if not block_size:
        raise ValueError("Block size must be positive")
    m = np.arange((_scalar_band(degree) if extended_degree else _band(degree)) + 1)
    if weights is not None:
        _check_input(weights)
        weights = np.asarray(weights)
        if weights.shape not in {(degree + 1,), (*phi.shape, degree + 1)}:
            raise ValueError("Expected degree weights for all sites or one per site")
    for start in range(0, phi.size, block_size):
        part = slice(start, start + block_size)
        cos, sin = _longitude_factors(lam.flat[part][:, None], m)
        block = None
        if weights is not None:
            if weights.ndim == 1:
                block = _real(weights)
            else:
                # A reshape of a transposed batch can copy the entire input.
                indices = np.unravel_index(
                    np.arange(start, start + len(cos)), phi.shape
                )
                block = _real(weights[indices])
        yield (
            part,
            phi.flat[part],
            cos,
            sin,
            block,
        )


def _degree_sums(field, lat, cos, sin, gradient, *, extended_degree=False):
    # Retain degree sums for pairwise reduction, never a site-by-coefficient
    # matrix. The final axis is contiguous even for a one-site block.
    totals = np.empty((3 if gradient else 1, lat.size, field.degree + 1))
    start = 0
    for n, p, d, e in _rows(
        field.degree, lat, gradient=gradient, extended_degree=extended_degree
    ):
        stop = start + n + 1
        c, s = field.cosine[start:stop], field.sine[start:stop]
        a, b = cos[:, : n + 1], sin[:, : n + 1]
        aligned = c * a + s * b
        totals[0, :, n] = np.sum(p * aligned, axis=1)
        if gradient:
            totals[1, :, n] = np.sum(d * aligned, axis=1)
            totals[2, :, n] = np.sum(e * (s * a - c * b), axis=1)
        start = stop
    return totals


def _extended_values(field, lat, cos, sin):
    """Keep a separate exponent per order until after coefficient scaling."""
    totals = np.empty((lat.size, field.degree + 1))
    start = 0
    for n, (p, exponent), _, _ in _extended_rows(
        field.degree, lat, gradient=False, scaled=True
    ):
        stop = start + n + 1
        # A sectorial basis value alone can round to zero even when
        # its product with a finite coefficient is representable.
        c, ce = np.frexp(field.cosine[start:stop])
        s, se = np.frexp(field.sine[start:stop])
        a, ae = np.frexp(cos[:, : n + 1])
        b, be = np.frexp(sin[:, : n + 1])
        phase, shift = _scaled_sum(c * a, ce + ae, s * b, se + be, scaled=True)
        totals[:, n] = np.sum(np.ldexp(p * phase, exponent + shift), axis=1)
        start = stop
    return totals.sum(axis=-1)


def _series(field, lat, cos, sin, weights, gradient, *, extended_degree=False):
    if extended_degree:
        return _extended_values(field, lat, cos, sin)
    totals = _degree_sums(
        field, lat, cos, sin, gradient, extended_degree=extended_degree
    )
    if weights is not None:
        totals *= weights
    return totals.sum(axis=-1)


def synthesis(
    field,
    latitude,
    longitude,
    *,
    degree_weights=None,
    gradient=False,
    block_size=64,
    extended_degree=False,
):
    r"""Evaluate a real spherical harmonic series at ordered, paired sites.

    Parameters
    ----------
    field : Harmonics
        Fully normalised coefficients without Condon-Shortley phase,
        through degree 2190 by default.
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
    extended_degree : bool, optional
        Explicitly opt in to value-only unweighted paired angular synthesis
        through degree 3660. Default False retains degree 2190. Not available
        for derivatives or weighted fields.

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
    :func:`associated_legendre` for the angular factors. With the opt-in
    calculation, each order carries its own binary exponent until
    multiplication by the coefficients, including below degree 2251.
    This preserves small terms near the poles and matches the scaling
    of the opt-in scalar adjoint.
    Degree and order sums still use binary64 precision.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics, synthesis
    >>> model = Harmonics([2], [0])
    >>> synthesis(model, [0.1, 0.1], 0, degree_weights=[[1], [2]]).tolist()
    [2.0, 4.0]
    """
    if not isinstance(field, Harmonics) or not isinstance(gradient, bool):
        raise TypeError("Expected Harmonics and a boolean gradient flag")
    if type(extended_degree) is not bool:
        raise TypeError("Expected a boolean extended_degree flag")
    if extended_degree and (gradient or degree_weights is not None):
        raise ValueError("Extended degree requires unweighted value-only synthesis")
    (_scalar_band if extended_degree else _band)(field.degree)
    phi, lam = _sites(latitude, longitude)
    out = np.empty((3 if gradient else 1, phi.size))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, lat, cos, sin, weights in _blocks(
            field.degree,
            phi,
            lam,
            degree_weights,
            block_size,
            extended_degree=extended_degree,
        ):
            out[:, part] = _series(
                field,
                lat,
                cos,
                sin,
                weights,
                gradient,
                extended_degree=extended_degree,
            )
    if gradient:
        return AngularField(*(v.reshape(phi.shape) for v in out))
    return out[0].reshape(phi.shape)
