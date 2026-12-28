"""Signed first-order responses of gravitational observables."""

from typing import NamedTuple

import numpy as np
from scipy import sparse

from thegeodesy.metrology import Quantity, propagate, u
from thegeodesy.numerics import Harmonics

from ._harmonics import _parameters, harmonic_field
from ._level import _GM
from ._normal import _ACCEL, _POT
from ._tensor import harmonic_tensor


class GravityObservables(NamedTuple):
    """Potential, inward radial acceleration, magnitude and Cartesian components.

    All six vectors retain the same site order and source identities.
    """

    potential: Quantity
    inward: Quantity
    magnitude: Quantity
    x: Quantity
    y: Quantity
    z: Quantity


def _measured(value, unit):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity):
        raise TypeError("Supply a measurement with units")
    return value.to(unit)


def _fractional(q):
    """Zero-centred fractional responses of a nonzero scalar or vector."""
    x = q.nominal.magnitude
    responses = q.responses
    for effect in responses.values():
        effect.data /= np.repeat(np.atleast_1d(x), np.diff(effect.indptr))
    return Quantity.from_responses(np.zeros_like(x) * u.dimensionless, responses)


def _derivative(rows):
    n = len(rows)
    return sparse.csr_matrix(
        (rows.ravel(), np.arange(3 * n), np.arange(n + 1) * 3), shape=(n, 3 * n)
    )


def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def _project(potential, acceleration, radial, unit):
    return [
        potential,
        -_dot(radial, acceleration),
        _dot(unit, acceleration),
        *acceleration.T,
    ]


def harmonic_observables(
    coefficients,
    xyz,
    *,
    gm,
    reference_radius,
    omega=None,
    coefficient_modes=(),
    block_size=64,
):
    r"""Propagate signed errors to potential and acceleration at Cartesian sites.

    Parameters
    ----------
    coefficients : thegeodesy.numerics.Harmonics
        Nominal dimensionless fully normalised field.
    xyz : Quantity or pint.Quantity
        Body-fixed Cartesian lengths as one vector [x1, y1, z1, x2, ...].
        The positive z axis is the rotation axis. The origin is excluded.
    gm : Quantity or pint.Quantity
        Common positive scalar gravitational parameter in units of m³/s².
    reference_radius : pint.Quantity
        Exact positive scalar expansion radius.
    omega : pint.Quantity, optional
        Exact non-negative scalar rotation rate in angular units per second.
        Omit for gravitation alone.
    coefficient_modes : iterable of (Harmonics, Quantity), optional
        Signed dimensionless coefficient perturbations, each multiplied
        by a scalar dimensionless zero-mean error. Supply modes through
        at most the nominal degree. Only specified errors are propagated.
    block_size : int, optional
        Maximum sites per harmonic summation block, default 64.

    Returns
    -------
    GravityObservables
        Vectors of potential in m²/s², and inward radial acceleration,
        magnitude and Cartesian acceleration in m/s². Pint inputs are
        exact. Shared and unresolved sources retain their identities.

    Notes
    -----
    Use the gradient for position effects on potential and the Cartesian
    Hessian H for acceleration g. For radial unit vector e and radius r
    the derivative of the inward component is
    :math:`-e^T H-(g-(e^T g)e)^T/r`. Magnitude has derivative
    :math:`g^T H/|g|` and requires non-zero acceleration. Parameter and
    coefficient effects exclude rotation. All propagation is first order.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import harmonic_observables
    >>> from thegeodesy.metrology import Quantity
    >>> from thegeodesy.numerics import Harmonics
    >>> mass = Quantity(4e14*u.m**3/u.s**2, uncertainty=4e6)
    >>> field = harmonic_observables(Harmonics([1],[0]), [0,0,6400]*u.km,
    ...     gm=mass, reference_radius=6400*u.km)
    >>> round(float(field.inward.uncertainty.std.m_as(u.uGal)[0]), 6)
    9.765625
    """
    sites = _measured(xyz, u.m)
    mass = _measured(gm, _GM)
    _, _, rate = _parameters(
        coefficients, mass.nominal, reference_radius, omega, block_size
    )
    data = sites.nominal.magnitude
    if data.ndim != 1 or data.size % 3:
        raise ValueError("Supply one vector of Cartesian triples")
    points = data.reshape(-1, 3)
    x, y, z = points.T
    horizontal = np.hypot(x, y)
    radius = np.hypot(horizontal, z)
    if np.any(radius == 0) or not np.all(np.isfinite(radius)):
        raise ValueError("Supply finite positive radii")
    lat = np.arctan2(z, horizontal)
    lon = np.where(horizontal == 0, 0.0, np.arctan2(y, x))
    angles = (lat * u.rad, lon * u.rad, radius * u.m)
    options = dict(
        gm=mass.nominal, reference_radius=reference_radius, block_size=block_size
    )
    # Form the axes from Cartesian ratios. Reconstructing cos(pi/2)
    # would couple an exactly transverse error to the radial measurement.
    radial = points / radius[:, None]
    east = np.column_stack((-y, x, np.zeros_like(x)))
    east[horizontal == 0] = (0.0, 1.0, 0.0)
    east /= np.where(horizontal == 0, 1.0, horizontal)[:, None]
    frame = np.stack((radial, np.cross(radial, east), east), axis=1)

    def evaluate(series):
        f = harmonic_field(series, *angles, **options)
        local = np.column_stack([item.m_as(_ACCEL) for item in f[1:]])
        return f.potential.m_as(_POT), np.einsum("nji,nj->ni", frame, local)

    potential, gravitational = evaluate(coefficients)
    total = potential + 0.5 * (rate * horizontal) ** 2
    acceleration = gravitational.copy()
    acceleration[:, :2] += rate**2 * points[:, :2]
    norm = np.hypot(
        np.hypot(acceleration[:, 0], acceleration[:, 1]), acceleration[:, 2]
    )
    if np.any(norm == 0):
        raise ValueError("Acceleration magnitude is not differentiable at zero")
    unit = acceleration / norm[:, None]
    values = _project(total, acceleration, radial, unit)
    values[2] = norm

    h = harmonic_tensor(coefficients, *angles, omega=omega, **options).m_as(u.s**-2)
    tensor = frame.swapaxes(-1, -2) @ h @ frame
    tangent = acceleration + values[1][:, None] * radial
    inward = -np.einsum("ni,nij->nj", radial, tensor) - tangent / radius[:, None]
    magnitude = np.einsum("ni,nij->nj", unit, tensor)
    slopes = [acceleration, inward, magnitude, *tensor.transpose(1, 0, 2)]
    # Normalise the signed parameter responses before multiplying by
    # the field. A common fractional GM error can then cancel exactly
    # against the same fractional change in the coefficient series.
    fractional = _fractional(mass)
    mass_terms = _project(potential, gravitational, radial, unit)
    paths = [
        [(sites, _derivative(d)), (fractional, m[:, None])]
        for d, m in zip(slopes, mass_terms, strict=True)
    ]

    for mode, error in coefficient_modes:
        if not isinstance(mode, Harmonics) or mode.degree > coefficients.degree:
            raise ValueError("Invalid harmonic error mode")
        amplitude = _measured(error, u.dimensionless)
        if amplitude.nominal.shape or amplitude.nominal.magnitude != 0:
            raise ValueError("Expected a scalar zero-mean coefficient error")
        effects = _project(*evaluate(mode), radial, unit)
        for path, effect in zip(paths, effects, strict=True):
            path.append((amplitude, effect[:, None]))

    return GravityObservables(
        *(
            propagate(v * (_POT if i == 0 else _ACCEL), *paths[i])
            for i, v in enumerate(values)
        )
    )
