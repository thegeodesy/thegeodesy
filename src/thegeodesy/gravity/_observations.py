"""Signed first-order responses of gravitational observables."""

from collections.abc import Sequence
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

    Unselected fields are None. Selected vectors retain the same site
    order and source identities.
    """

    potential: Quantity | None
    inward: Quantity | None
    magnitude: Quantity | None
    x: Quantity | None
    y: Quantity | None
    z: Quantity | None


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


def _selection(fields):
    if fields is None:
        return GravityObservables._fields
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence of field names")
    names = tuple(fields)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("Expected string field names")
    if not names or len(set(names)) != len(names):
        raise ValueError("Select at least one field without duplicates")
    for name in names:
        if name not in GravityObservables._fields:
            raise ValueError(f"Unknown gravity observable {name!r}")
    return names


def harmonic_observables(
    coefficients,
    xyz,
    *,
    gm,
    reference_radius,
    omega=None,
    coefficient_modes=(),
    block_size=64,
    fields=None,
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
    fields : sequence of str, optional
        Select distinct names from "potential", "inward", "magnitude",
        "x", "y" and "z". The default None selects all six. Use a
        one-element tuple for a single observable.

    Returns
    -------
    GravityObservables
        Vectors of potential in m²/s², and inward radial acceleration,
        magnitude and Cartesian acceleration in m/s². Pint inputs are
        exact. Unselected fields are None in the fixed return order.
        Inward is positive towards the centre. Shared and unresolved
        sources retain their identities.

    Raises
    ------
    TypeError
        If fields is a bare string or is not a sequence of strings.
    ValueError
        For empty, repeated or unknown fields, invalid sites or modes,
        or zero acceleration at any site when magnitude is selected.

    Notes
    -----
    The gravitational term of degree :math:`n` in [1]_ has radial
    dependence :math:`V_n \propto r^{-(n+1)}`. Its inward acceleration
    is :math:`-\partial_r V_n=(n+1)V_n/r`. Include centrifugal potential
    only when an angular rate is supplied.

    Write :math:`g` and :math:`H` for the Cartesian gradient and Hessian
    of the total potential. For position :math:`x` and radial unit vector
    :math:`e=x/r`, the derivative of :math:`e` is :math:`(I-ee^T)/r`.
    Thus the position derivative of :math:`-e^Tg` is
    :math:`-e^T H-(g-(e^T g)e)^T/r`, even when :math:`g=0`. Only
    magnitude requires non-zero acceleration, for its derivative
    :math:`g^T H/|g|`. Parameter and coefficient effects exclude
    rotation. All propagation is first order.

    References
    ----------
    .. [1] Barthelmes, F. (2013). Definition of Functionals of the
       Geopotential and Their Calculation from Spherical Harmonic Models.
       GFZ STR 09/02, revised edition, equation (108).
       https://icgem.gfz.de/docs/str-0902-revised.pdf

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
    >>> pair = harmonic_observables(Harmonics([1], [0]), [0, 0, 6400]*u.km,
    ...     gm=mass, reference_radius=6400*u.km, fields=("potential", "inward"))
    >>> float(pair.inward.nominal.m_as(u.m/u.s**2)[0]), pair.magnitude
    (9.765625, None)
    """
    names = _selection(fields)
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
    position_effects = bool(sites.responses)
    potential_only = names == ("potential",)
    if position_effects or not potential_only:
        # Form the axes from Cartesian ratios. Reconstructing cos(pi/2)
        # would couple an exactly transverse error to the radial measurement.
        radial = points / radius[:, None]
        east = np.column_stack((-y, x, np.zeros_like(x)))
        east[horizontal == 0] = (0.0, 1.0, 0.0)
        east /= np.where(horizontal == 0, 1.0, horizontal)[:, None]
        frame = np.stack((radial, np.cross(radial, east), east), axis=1)

    def evaluate(series, *, cartesian):
        f = harmonic_field(series, *angles, **options)
        if not cartesian:
            return f.potential.m_as(_POT), None
        local = np.column_stack([item.m_as(_ACCEL) for item in f[1:]])
        return f.potential.m_as(_POT), np.einsum("nji,nj->ni", frame, local)

    potential, gravitational = evaluate(
        coefficients, cartesian=position_effects or not potential_only
    )
    total = potential + 0.5 * (rate * horizontal) ** 2
    acceleration = None
    if gravitational is not None:
        acceleration = gravitational.copy()
        acceleration[:, :2] += rate**2 * points[:, :2]
    unit = None
    if "magnitude" in names:
        norm = np.hypot(
            np.hypot(acceleration[:, 0], acceleration[:, 1]), acceleration[:, 2]
        )
        if np.any(norm == 0):
            raise ValueError("Acceleration magnitude is not differentiable at zero")
        unit = acceleration / norm[:, None]

    def project(potential, vector, *, nominal=False):
        result = {}
        if "potential" in names:
            result["potential"] = potential
        if "inward" in names:
            result["inward"] = -_dot(radial, vector)
        if unit is not None:
            result["magnitude"] = norm if nominal else _dot(unit, vector)
        for i, axis in enumerate("xyz"):
            if axis in names:
                result[axis] = vector[:, i]
        return result

    values = project(total, acceleration, nominal=True)
    paths = {name: [] for name in names}
    if position_effects:
        if "potential" in names:
            paths["potential"].append((sites, _derivative(acceleration)))
        if not potential_only:
            h = harmonic_tensor(coefficients, *angles, omega=omega, **options).m_as(
                u.s**-2
            )
            tensor = frame.swapaxes(-1, -2) @ h @ frame
            if "inward" in names:
                # Differentiating e = p/r contributes the tangential term.
                tangent = acceleration + values["inward"][:, None] * radial
                inward = (
                    -np.einsum("ni,nij->nj", radial, tensor) - tangent / radius[:, None]
                )
                paths["inward"].append((sites, _derivative(inward)))
            if unit is not None:
                magnitude = np.einsum("ni,nij->nj", unit, tensor)
                paths["magnitude"].append((sites, _derivative(magnitude)))
            for i, axis in enumerate("xyz"):
                if axis in names:
                    paths[axis].append((sites, _derivative(tensor[:, i])))

    # A common fractional GM error can cancel the opposite series error.
    if mass.responses:
        fractional = _fractional(mass)
        for name, effect in project(potential, gravitational).items():
            paths[name].append((fractional, effect[:, None]))

    for mode, error in coefficient_modes:
        if not isinstance(mode, Harmonics) or mode.degree > coefficients.degree:
            raise ValueError("Invalid harmonic error mode")
        amplitude = _measured(error, u.dimensionless)
        if amplitude.nominal.shape or amplitude.nominal.magnitude != 0:
            raise ValueError("Expected a scalar zero-mean coefficient error")
        for name, effect in project(
            *evaluate(mode, cartesian=not potential_only)
        ).items():
            paths[name].append((amplitude, effect[:, None]))

    return GravityObservables(
        *(
            propagate(
                values[name] * (_POT if name == "potential" else _ACCEL), *paths[name]
            )
            if name in values
            else None
            for name in GravityObservables._fields
        )
    )
