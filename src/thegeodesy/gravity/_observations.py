"""Signed first-order responses of gravitational observables."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy import sparse

from thegeodesy.metrology import Quantity, propagate, u
from thegeodesy.numerics import Harmonics
from thegeodesy.numerics._synthesis import _degree_sums, _longitude_factors

from ._harmonics import _parameters, _points, _powers, harmonic_field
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


class SelectedGravityObservables(NamedTuple):
    """Selected signed observables including the second outward radial derivative.

    The first six fields follow GravityObservables. The additional scalar
    radial_second has units s⁻². Unrequested fields are None.
    """

    potential: Quantity | None
    inward: Quantity | None
    magnitude: Quantity | None
    x: Quantity | None
    y: Quantity | None
    z: Quantity | None
    radial_second: Quantity | None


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
        if name not in SelectedGravityObservables._fields:
            raise ValueError(f"Unknown gravity observable {name!r}")
    return names


def _radial_gradient(coefficients, lat, lon, radius, mass, a, block_size):
    # The Cartesian derivative of the scalar V_rr is the spherical
    # gradient of that scalar, not a fixed-axis third tensor component.
    n = np.arange(coefficients.degree + 1) + 1
    result = np.empty((radius.size, 3))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, phi, lam, distance in _points(lat, lon, radius, block_size):
            cosine, sine = _longitude_factors(lam[:, None], n - 1)
            sums = _degree_sums(coefficients, phi, cosine, sine, True)
            sums *= _powers(coefficients.degree, a, distance) * n * (n + 1)
            sums[0] *= -(n + 2)
            # Avoid forming r**4 when the quotient itself is representable.
            scale = mass / distance / distance / distance / distance
            result[part] = sums.sum(axis=-1).T * scale[:, None]
    return result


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
        "x", "y", "z" and "radial_second". The default None selects the
        original six observables, excluding radial_second. Use a
        one-element tuple for a single observable.

    Returns
    -------
    GravityObservables or SelectedGravityObservables
        Vectors of potential in m²/s², and inward radial acceleration,
        magnitude and Cartesian acceleration in m/s². Pint inputs are
        exact. Unselected fields are None in the fixed return order.
        Inward is positive towards the centre. Shared and unresolved
        sources retain their identities. Requesting radial_second returns
        the additional outward second radial derivative in s⁻². Its
        position response differentiates this scalar at each site.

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

    The second radial derivative of each degree is
    :math:`R_n=(n+1)(n+2)V_n/r^2`. Its radial position derivative is
    :math:`-(n+3)R_n/r`, and its angular derivatives divided by r
    give the two horizontal components of the scalar gradient. The
    centrifugal part is :math:`\omega^2(1-e_z^2)`. Differentiating
    the site's radial unit vector gives its position response. No full
    third derivative tensor is formed for this observable.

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
    >>> radial = harmonic_observables(Harmonics([1], [0]), [2,0,0]*u.m,
    ...     gm=20*u.m**3/u.s**2, reference_radius=2*u.m,
    ...     fields=("radial_second",))
    >>> radial.radial_second.nominal.m_as(u.s**-2).tolist()
    [5.0]
    """
    names = _selection(fields)
    second = "radial_second" in names
    vector = any(name not in ("potential", "radial_second") for name in names)
    sites = _measured(xyz, u.m)
    mass = _measured(gm, _GM)
    mu, a, rate = _parameters(
        coefficients, mass.nominal, reference_radius, omega, block_size
    )
    data = np.asarray(sites.nominal.magnitude, dtype=float)
    if data.ndim != 1 or not data.size or data.size % 3:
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
    if position_effects or vector:
        # Form the axes from Cartesian ratios. Reconstructing cos(pi/2)
        # would couple an exactly transverse error to the radial measurement.
        radial = points / radius[:, None]
        east = np.column_stack((-y, x, np.zeros_like(x)))
        east[horizontal == 0] = (0.0, 1.0, 0.0)
        east /= np.where(horizontal == 0, 1.0, horizontal)[:, None]
        frame = np.stack((radial, np.cross(radial, east), east), axis=1)

    def evaluate(series, *, cartesian):
        # Consume each mode once, even when several observables share it.
        quantities = None
        if second:
            quantities = ["radial_second"]
            if "potential" in names:
                quantities.append("potential")
            if cartesian:
                quantities.append("vector")
        f = harmonic_field(series, *angles, quantities=quantities, **options)
        potential = f.potential.m_as(_POT) if "potential" in names else None
        rr = f.radial_second.m_as(u.s**-2) if second else None
        acceleration = None
        if cartesian:
            local = np.column_stack(
                [item.m_as(_ACCEL) for item in (f.outward, f.north, f.east)]
            )
            acceleration = np.einsum("nji,nj->ni", frame, local)
        return potential, acceleration, rr

    potential, gravitational, rr = evaluate(
        coefficients, cartesian=vector or (position_effects and "potential" in names)
    )
    total = (
        potential + 0.5 * (rate * horizontal) ** 2 if potential is not None else None
    )
    total_rr = rr + (rate * (horizontal / radius)) ** 2 if second else None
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

    def project(potential, vector, radial_second, *, nominal=False):
        result = {}
        if second:
            result["radial_second"] = radial_second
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

    values = project(total, acceleration, total_rr, nominal=True)
    paths = {name: [] for name in names}
    if position_effects:
        if "potential" in names:
            paths["potential"].append((sites, _derivative(acceleration)))
        if second:
            gradient = _radial_gradient(
                coefficients, lat, lon, radius, mu, a, block_size
            )
            cartesian = np.einsum("nji,nj->ni", frame, gradient)
            # The centrifugal term depends on the site's radial direction.
            ez = radial[:, 2]
            factor = 2 * rate**2 * ez / radius
            cartesian[:, :2] += (factor * ez)[:, None] * radial[:, :2]
            # Near the axis, 1 - ez² loses the vertical response.
            cartesian[:, 2] -= factor * (horizontal / radius) ** 2
            paths["radial_second"].append((sites, _derivative(cartesian)))
        if vector:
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
        for name, effect in project(potential, gravitational, rr).items():
            paths[name].append((fractional, effect[:, None]))

    for mode, error in coefficient_modes:
        if not isinstance(mode, Harmonics) or mode.degree > coefficients.degree:
            raise ValueError("Invalid harmonic error mode")
        amplitude = _measured(error, u.dimensionless)
        if amplitude.nominal.shape or amplitude.nominal.magnitude != 0:
            raise ValueError("Expected a scalar zero-mean coefficient error")
        for name, effect in project(*evaluate(mode, cartesian=vector)).items():
            paths[name].append((amplitude, effect[:, None]))

    result = SelectedGravityObservables if second else GravityObservables
    units = {"potential": _POT, "radial_second": u.s**-2}
    return result(
        *(
            propagate(values[name] * units.get(name, _ACCEL), *paths[name])
            if name in values
            else None
            for name in result._fields
        )
    )
