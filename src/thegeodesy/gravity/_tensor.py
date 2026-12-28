"""Spatial derivatives in orthonormal frames at each field point."""

import numpy as np

from thegeodesy.metrology import u
from thegeodesy.numerics._legendre import _east, _north, _rows
from thegeodesy.numerics._synthesis import _longitude_factors

from ._harmonics import _coordinates, _parameters, _points, _powers
from ._normal import _latitude, _values


def _frame(phi, lam):
    s, c = np.sin(phi), np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
    x, y = _longitude_factors(lam)
    axes = ((c * x, c * y, s), (-s * x, -s * y, c), (-y, x, np.zeros_like(phi)))
    return np.moveaxis(np.array(axes), (0, 1), (-2, -1))


def spherical_frame(latitude, longitude):
    """Return the direction cosines of the local spherical axes.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Geocentric latitude in [-90, 90] degrees and east longitude,
        in angular units. Pair matching shapes or supply a scalar.
        At a pole the supplied longitude fixes the horizontal directions.

    Returns
    -------
    numpy.ndarray
        Matrices B of shape (*site_shape, 3, 3) with outward, north,
        east unit vectors as rows in body-fixed Cartesian coordinates.
        This order is left-handed. Use B v and B H B.T for a Cartesian
        vector and Hessian respectively at a single site.
    """
    phi, lam = _latitude(latitude), _values(longitude, u.rad)
    if (
        not phi.size
        or not lam.size
        or (phi.ndim and lam.ndim and phi.shape != lam.shape)
    ):
        raise ValueError("Supply matching shapes or scalar angles")
    return _frame(*np.broadcast_arrays(phi, lam))


def _tensor(coefficients, lat, lon, weights):
    cos, sin = _longitude_factors(lon[:, None], np.arange(coefficients.degree + 1))
    previous = np.empty((len(lat), 0))
    totals = np.empty((5, len(lat), coefficients.degree + 1))
    start = 0
    for n, p, d, e in _rows(coefficients.degree, lat, gradient=True):
        end = start + n + 1
        c, s = coefficients.cosine[start:end], coefficients.sine[start:end]
        x, y = cos[:, : n + 1], sin[:, : n + 1]
        aligned = c * x + s * y
        across = s * x - c * y
        # Differentiate in latitude a second time. The east factor is
        # a linear combination of the preceding degree at every latitude.
        dd = _north(n, d)
        de = _east(n, previous)
        previous = d
        totals[0, :, n] = (n + 1) * (n + 2) * np.sum(p * aligned, axis=1)
        totals[1, :, n] = -(n + 2) * np.sum(d * aligned, axis=1)
        totals[2, :, n] = -(n + 2) * np.sum(e * across, axis=1)
        totals[3, :, n] = np.sum((dd - (n + 1) * p) * aligned, axis=1)
        totals[4, :, n] = np.sum(de * across, axis=1)
        start = end

    rr, rn, re, nn, ne = (totals * weights).sum(axis=-1)
    # Each external solid harmonic is harmonic outside the origin.
    return np.moveaxis(
        np.array([[rr, rn, re], [rn, nn, ne], [re, ne, -rr - nn]]), -1, 0
    )


def harmonic_tensor(
    coefficients,
    latitude,
    longitude,
    radius,
    *,
    gm,
    reference_radius,
    omega=None,
    block_size=64,
):
    r"""Evaluate the spatial Hessian of the exterior potential at paired sites.

    Parameters
    ----------
    coefficients : thegeodesy.numerics.Harmonics
        Dimensionless fully normalised coefficients through degree 2190.
    latitude, longitude, radius : pint.Quantity
        Paired geocentric angles and positive radii as for :func:`harmonic_field`.
    gm, reference_radius : pint.Quantity
        Positive scalar gravitational parameter and expansion radius.
    omega : pint.Quantity, optional
        Rotation rate about the polar axis in angular units per second.
        Omit for the gravitational Hessian alone.
    block_size : int, optional
        Maximum simultaneous sites, default 64.

    Returns
    -------
    pint.Quantity
        Symmetric acceleration gradients in s⁻² with shape (*site_shape,
        3, 3) in orthonormal outward, north and east axes. Apply
        :math:`B^T H B` with :func:`spherical_frame` for Cartesian axes.

    Notes
    -----
    Differentiate the potential in :func:`harmonic_field` in a locally
    fixed frame. For degree n the radial factor is (n+1)(n+2), each
    radial-horizontal derivative has factor -(n+2), and the north
    diagonal contains the latitude second derivative minus (n+1) times
    the value, all scaled by :math:`GM(a/r)^n/r^3`. The east diagonal
    follows from Laplace's equation. Rotation adds the Cartesian
    diagonal :math:`(\omega^2,\omega^2,0)` transformed to local axes.
    """
    mass, a, rate = _parameters(coefficients, gm, reference_radius, omega, block_size)
    phi, lam, r = _coordinates(latitude, longitude, radius)
    result = np.empty((r.size, 3, 3))
    with np.errstate(over="raise", under="ignore", invalid="raise"):
        for part, lat, lon, distance in _points(phi, lam, r, block_size):
            weights = _powers(coefficients.degree, a, distance)
            result[part] = (
                _tensor(coefficients, lat, lon, weights)
                * (mass / distance**3)[:, None, None]
            )
            if rate:
                frame = _frame(lat, lon)[..., :2]
                result[part] += rate**2 * (frame @ frame.swapaxes(-1, -2))
    return result.reshape((*r.shape, 3, 3)) / u.s**2
