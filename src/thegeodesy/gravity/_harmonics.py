"""Physical scaling of exterior real harmonic expansions."""

from typing import NamedTuple

import numpy as np

from thegeodesy.metrology import u
from thegeodesy.numerics import Harmonics, synthesis
from thegeodesy.numerics._coefficients import _degree
from thegeodesy.numerics._legendre import _band

from ._level import _GM, _RATE
from ._normal import _ACCEL, _POT, _latitude, _values


class HarmonicField(NamedTuple):
    """Potential (m²/s²) and spherical components of its gradient (m/s²).

    Outward is radial away from the centre. North follows increasing
    geocentric latitude and east increasing longitude. Gravity includes
    the centrifugal term only when a rotation rate was supplied.
    """

    potential: u.Quantity
    outward: u.Quantity
    north: u.Quantity
    east: u.Quantity

    @property
    def magnitude(self):
        """Return the non-negative acceleration norm in m/s²."""
        return np.hypot(self.outward, np.hypot(self.north, self.east))


def _constant(value, unit):
    number = _values(value, unit)
    if number.ndim or number <= 0:
        raise ValueError("Expected a positive scalar parameter")
    return float(number)


def _powers(degree, a, r):
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        return (a / r[..., None]) ** np.arange(degree + 1)


def radial_factors(degree, radius, *, reference_radius):
    r"""Return the degree factors :math:`(a/r)^n` of an exterior potential.

    Parameters
    ----------
    degree : int
        Highest degree from 0 to 2190.
    radius : pint.Quantity
        Positive site radii r, scalar or array, in length units.
    reference_radius : pint.Quantity
        Positive scalar expansion radius a in length units.

    Returns
    -------
    numpy.ndarray
        Dimensionless factors starting at degree zero along a new last
        axis. The common GM/r is excluded. Below a, factors can amplify
        high degrees. Overflow raises FloatingPointError.
    """
    r = _values(radius, u.m)
    if not r.size or np.any(r <= 0):
        raise ValueError("Expected positive radii")
    return _powers(_band(degree), _constant(reference_radius, u.m), r)


def _coordinates(latitude, longitude, radius):
    phi, lam, r = _latitude(latitude), _values(longitude, u.rad), _values(radius, u.m)
    shapes = {x.shape for x in (phi, lam, r) if x.ndim}
    if len(shapes) > 1 or not all(x.size for x in (phi, lam, r)) or np.any(r <= 0):
        raise ValueError("Pair non-empty equal shapes or scalars with positive radii")
    return np.broadcast_arrays(phi, lam, r)


def _parameters(coefficients, gm, reference_radius, omega, block_size):
    if not isinstance(coefficients, Harmonics):
        raise TypeError("Expected real harmonic coefficients")
    _band(coefficients.degree)
    if not _degree(block_size):
        raise ValueError("Block size must be positive")
    mass, a = _constant(gm, _GM), _constant(reference_radius, u.m)
    rate = 0.0
    if omega is not None:
        rate = _values(omega, _RATE)
        if rate.ndim or rate < 0 or omega.to_base_units().units != _RATE:
            raise ValueError("Expected a non-negative scalar angular rate")
    return mass, a, float(rate)


def _points(phi, lam, r, size):
    for start in range(0, r.size, int(size)):
        part = slice(start, start + int(size))
        yield part, phi.flat[part], lam.flat[part], r.flat[part]


def harmonic_field(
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
    r"""Evaluate an exterior gravitational potential and its gradient.

    Parameters
    ----------
    coefficients : thegeodesy.numerics.Harmonics
        Dimensionless real coefficients through degree 2190. The monopole
        is explicit. Use C00 = 1 for GM/r or zero for a residual series.
    latitude, longitude : pint.Quantity
        Geocentric latitude within [-90, 90] degrees and east longitude
        in angular units. The meridian defines north and east at a pole.
    radius : pint.Quantity
        Positive geocentric distances. Pair equal shapes or supply scalar
        coordinates. Radii can vary at repeated angular coordinates.
    gm : pint.Quantity
        Positive scalar gravitational parameter in units of m³/s².
    reference_radius : pint.Quantity
        Positive scalar expansion radius a in length units.
    omega : pint.Quantity, optional
        Non-negative scalar angular speed about the polar axis. Omit
        for gravitation alone. Supply rad/s to include rotation.
    block_size : int, optional
        Maximum simultaneous sites, default 64.

    Returns
    -------
    HarmonicField
        Potential and outward, north and east acceleration, in site order.
        For the monopole the outward component is negative.

    Notes
    -----
    For angular degree sums :math:`Y_n` the potential is
    :math:`V=GM/r\sum_n(a/r)^nY_n`. Differentiation multiplies each
    term by :math:`-(n+1)/r` radially. The optional centrifugal
    potential is :math:`\omega^2 r^2 \cos^2\phi/2`. Evaluation below
    the reference radius continues the finite expansion without testing
    physical convergence. See Barthelmes (2013), STR09/02, revised,
    https://icgem.gfz.de/docs/str-0902-revised.pdf.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import harmonic_field
    >>> from thegeodesy.numerics import Harmonics
    >>> result = harmonic_field(Harmonics([1],[0]), 0*u.deg, 0*u.deg,
    ...     6400*u.km, gm=4.096e14*u.m**3/u.s**2, reference_radius=6400*u.km)
    >>> float(result.outward.m_as(u.m/u.s**2))
    -10.0
    """
    mass, a, rate = _parameters(coefficients, gm, reference_radius, omega, block_size)
    phi, lam, r = _coordinates(latitude, longitude, radius)
    degree = coefficients.degree
    factors = -(np.arange(degree + 1) + 1)
    output = np.empty((4, r.size))

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, lat, lon, distance in _points(phi, lam, r, block_size):
            weights = _powers(degree, a, distance)
            value, north, east = synthesis(
                coefficients,
                lat,
                lon,
                degree_weights=weights,
                gradient=True,
                block_size=block_size,
            )
            outward = synthesis(
                coefficients,
                lat,
                lon,
                degree_weights=weights * factors,
                block_size=block_size,
            )
            v = mass / distance
            g = v / distance
            cos = np.where(abs(lat) == np.pi / 2, 0.0, np.cos(lat))
            rotation = rate**2 * distance * cos
            output[0, part] = v * value + 0.5 * rotation * distance * cos
            output[1, part] = g * outward + rotation * cos
            output[2, part] = g * north - rotation * np.sin(lat)
            output[3, part] = g * east

    potential, outward, north, east = output.reshape((4, *r.shape))
    return HarmonicField(
        potential * _POT, outward * _ACCEL, north * _ACCEL, east * _ACCEL
    )
