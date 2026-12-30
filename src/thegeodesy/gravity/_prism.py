"""Exterior Newtonian attraction of a uniform rectangular prism."""

from itertools import product
from typing import NamedTuple

import numpy as np

from thegeodesy import u
from thegeodesy.conventions import constants

from ._attraction import _gravitational_constant
from ._normal import _ACCEL, _POT, _values


class PrismField(NamedTuple):
    """Potential (m²/s²), gradient (m/s²) and spatial Hessian (s⁻²).

    The final vector and matrix axes follow the supplied Cartesian axes.
    """

    potential: u.Quantity
    acceleration: u.Quantity
    hessian: u.Quantity

    @property
    def invariants(self):
        """Trace, sum of principal minors and determinant of the Hessian."""
        h = self.hessian.m_as(u.s**-2)
        tr = np.trace(h, axis1=-2, axis2=-1)
        second = (tr**2 - np.einsum("...ij,...ji->...", h, h)) / 2
        return tr / u.s**2, second / u.s**4, np.linalg.det(h) / u.s**6


def _angles(x, y, z, r):
    # Principal arctan(yz/xr). At x=0 the exterior double difference
    # vanishes since at least one transverse interval excludes zero.
    return np.arctan2(y * z * np.sign(x), abs(x) * r)


def _logs(x, y, z, r):
    # Rationalise r+x on the negative half axis. Along an extension
    # of an edge the divergent transverse term cancels between ends.
    out = np.empty_like(r)
    positive = x >= 0
    out[positive] = np.log(r[positive] + x[positive])
    q = np.hypot(y, z)
    other = (~positive) & (q != 0)
    out[other] = 2 * np.log(q[other]) - np.log(r[other] - x[other])
    ray = (~positive) & (q == 0)
    out[ray] = -np.log(-2 * x[ray])
    return out


def _corners(lo, hi, points):
    # For each corner form x,y,z relative to the evaluation point.
    # Normalise lengths to remove the arbitrary log reference scale.
    length = np.max(hi - lo)
    p = np.zeros(len(points))
    g = np.zeros_like(points)
    h = np.zeros((len(points), 3, 3))
    for bits in product((0, 1), repeat=3):
        sign = 1 if sum(bits) % 2 else -1
        xyz = (np.where(bits, hi, lo) - points) / length
        r = np.hypot.reduce(xyz, axis=1)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            x, y, z = xyz[:, i], xyz[:, j], xyz[:, k]
            log = _logs(x, y, z, r)
            angle = _angles(x, y, z, r)
            p += sign * (y * z * log - 0.5 * x * x * angle)
            g[:, i] += sign * x * angle
            g[:, j] -= sign * z * log
            g[:, k] -= sign * y * log
            h[:, i, i] -= sign * angle
            h[:, j, k] += sign * log
            h[:, k, j] += sign * log
    return p * length**2, g * length, h


def _distant(offset, half, order):
    # Far from the mass, a triple difference loses significant digits.
    # Integrate the smooth Newton kernel over the scaled source instead.
    t, w = np.polynomial.legendre.leggauss(order)
    nodes = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3) * half
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel() * np.prod(half)
    d = offset[:, None, :] + nodes
    r = np.sqrt(np.einsum("nki,nki->nk", d, d))
    n = d / r[..., None]
    p = weights / r
    g = np.einsum("nk,nki->ni", p / r, n)
    a = p / r**2
    h = 3 * np.einsum("nk,nki,nkj->nij", a, n, n) - a.sum(axis=1)[
        :, None, None
    ] * np.eye(3)
    return p.sum(axis=1), g, h


def prism_field(bounds, xyz, *, density, gravitational_constant=None):
    r"""Evaluate the exterior gravity of a homogeneous rectangular prism.

    Parameters
    ----------
    bounds : pint.Quantity
        Lengths of shape (6,) ordered as x₁, x₂, y₁, y₂, z₁, z₂, with
        strictly increasing limits on each axis. For east, north, down
        these are west, east, south, north, top, bottom.
    xyz : pint.Quantity
        Exterior positions of shape (..., 3) in the same Cartesian frame
        and length units convertible to metres. A single point is valid.
    density : pint.Quantity
        Scalar density or signed density contrast in mass per volume.
    gravitational_constant : pint.Quantity, optional
        Positive scalar Newtonian constant in m³/(kg s²) or equivalent
        units. The default is CODATA 2022, 6.67430e-11 m³/(kg s²) [2]_.

    Returns
    -------
    PrismField
        Positive potential for positive density, acceleration towards
        the prism and its symmetric spatial derivative. Leading dimensions
        follow the sites.

    Raises
    ------
    TypeError, ValueError
        For invalid inputs, reversed bounds or points in or on the prism.

    Notes
    -----
    Integrate :math:`G \rho / |x'-x|` over the prism [1]_. Differentiate
    with respect to the observation point x. Near the source, use the
    alternating sum of corner primitives with principal arctangents
    and paired logarithmic limits. Very thin prisms can suffer subtractive
    cancellation. Beyond eight half diagonals use six-point Gauss-Legendre
    integration per axis, reducing to three points beyond 256 half
    diagonals as the kernel approaches that of a point mass. For aspect
    ratios above 50, start integration earlier with 14 points per axis
    between 2.5 and eight half diagonals to limit cancellation.

    References
    ----------
    .. [1] Nagy, Papp and Benedek (2000), The gravitational potential and
       its derivatives for the prism, Journal of Geodesy 74, 552-560,
       doi:10.1007/s001900000116, with corrections (2002).
    .. [2] NIST (2024). CODATA Recommended Values of the Fundamental
       Physical Constants: 2022. SP 961, Newtonian constant of gravitation.
       https://physics.nist.gov/cuu/pdf/wall_2022.pdf

    Examples
    --------
    >>> from thegeodesy import u
    >>> p = prism_field([-1,1,-1,1,-1,1]*u.m, [0,0,-3]*u.m,
    ...                 density=2.67*u.g/u.cm**3)
    >>> bool(p.acceleration[2].magnitude > 0)
    True
    """
    gravity = _gravitational_constant(
        constants.G if gravitational_constant is None else gravitational_constant
    )
    limits = _values(bounds, u.m)
    pos = _values(xyz, u.m)
    rho = _values(density, u.kg / u.m**3)
    if limits.shape != (6,) or rho.ndim or not pos.size or pos.shape[-1:] != (3,):
        raise ValueError("Expected six bounds, scalar density and Cartesian triples")
    lo, hi = limits[::2], limits[1::2]
    if np.any(lo >= hi):
        raise ValueError("Supply strictly increasing bounds")
    points = pos.reshape(-1, 3)
    if np.any(np.all((points >= lo) & (points <= hi), axis=1)):
        raise ValueError("Point within or on prism")
    half = (hi - lo) / 2
    offset = lo + half - points
    q = np.hypot.reduce(offset, axis=1) / np.hypot.reduce(half)
    p = np.empty(len(points))
    g = np.empty_like(points)
    h = np.empty((len(points), 3, 3))
    near = 2.5 if half.max() > 50 * half.min() else 8
    for mask, order in (
        (q <= near, 0),
        ((q > near) & (q <= 8), 14),
        ((q > 8) & (q <= 256), 6),
        (q > 256, 3),
    ):
        indices = np.flatnonzero(mask)
        size = 8192 if not order else min(4096, 220000 // order**3)
        for start in range(0, len(indices), size):
            idx = indices[start : start + size]
            if order:
                p[idx], g[idx], h[idx] = _distant(offset[idx], half, order)
            else:
                p[idx], g[idx], h[idx] = _corners(lo, hi, points[idx])
    # Reflection symmetry forces the perpendicular acceleration and
    # mixed derivatives to vanish on each central plane.
    for i in range(3):
        on_plane = (points[:, i] - lo[i]) == (hi[i] - points[:, i])
        g[on_plane, i] = 0
        for j in range(3):
            if i != j:
                h[on_plane, i, j] = h[on_plane, j, i] = 0
    scale = gravity * rho
    shape = pos.shape[:-1]
    return PrismField(
        p.reshape(shape) * scale * _POT,
        g.reshape(pos.shape) * scale * _ACCEL,
        h.reshape((*shape, 3, 3)) * scale / u.s**2,
    )
