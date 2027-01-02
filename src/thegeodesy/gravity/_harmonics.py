"""Physical scaling of exterior real harmonic expansions."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from thegeodesy.metrology import u
from thegeodesy.numerics import Harmonics, synthesis
from thegeodesy.numerics._coefficients import _degree
from thegeodesy.numerics._legendre import _band
from thegeodesy.numerics._synthesis import _degree_sums, _longitude_factors

from ._extended_field import _physical_band
from ._level import _GM, _RATE
from ._normal import _ACCEL, _POT, _latitude, _values
from ._scaled_weights import _coefficient_bits, _needs_scaled_weights, _physical_sums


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


class SelectedHarmonicField(NamedTuple):
    """Requested potential, spherical acceleration and second radial derivative.

    Unrequested quantities are None. Units are m²/s², m/s² and s⁻²,
    respectively. The vector uses outward, north and east axes.
    """

    potential: u.Quantity | None
    outward: u.Quantity | None
    north: u.Quantity | None
    east: u.Quantity | None
    radial_second: u.Quantity | None

    @property
    def magnitude(self):
        """Return the acceleration norm, or None if the vector was omitted."""
        if self.outward is None:
            return None
        return np.hypot(self.outward, np.hypot(self.north, self.east))


def _quantity_names(quantities):
    """Validate the supported physical quantities before allocating outputs."""
    allowed = {"potential", "vector", "radial_second"}
    if isinstance(quantities, str):
        raise ValueError("Supply a sequence of requested quantities")
    if not isinstance(quantities, Sequence) or not all(
        isinstance(name, str) for name in quantities
    ):
        raise TypeError("Supply a sequence of quantity names")
    requested = tuple(quantities)
    if (
        not requested
        or not set(requested) <= allowed
        or len(set(requested)) != len(requested)
    ):
        raise ValueError(
            "Choose distinct potential, vector or radial_second quantities"
        )
    return requested


def _selected(coefficients, phi, lam, r, mass, a, rate, block_size, requested, scaled):
    potential = "potential" in requested
    vector = "vector" in requested
    radial = "radial_second" in requested
    active = (potential, vector, vector, vector, radial)
    output = [np.empty(r.size) if flag else None for flag in active]
    n = np.arange(coefficients.degree + 1) + 1
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for part, lat, lon, distance in _points(phi, lam, r, block_size):
            if scaled:
                values = _physical_sums(
                    coefficients, lat, lon, distance, mass, a, active
                )
                cos = np.where(abs(lat) == np.pi / 2, 0.0, np.cos(lat))
                frequency = rate * cos
                if potential or vector:
                    speed = frequency * distance
                if potential:
                    output[0][part] = values[0] + 0.5 * speed * speed
                if vector:
                    output[1][part] = values[1] + frequency * speed
                    output[2][part] = values[2] - speed * (rate * np.sin(lat))
                    output[3][part] = values[3]
                if radial:
                    output[4][part] = values[4] + frequency**2
                continue
            weights = _powers(coefficients.degree, a, distance)
            # One degree recurrence per block, even for all three quantities.
            cosine, sine = _longitude_factors(lon[:, None], n - 1)
            sums = _degree_sums(coefficients, lat, cosine, sine, vector)
            sums *= weights
            v = mass / distance
            cos = np.where(abs(lat) == np.pi / 2, 0.0, np.cos(lat))
            if potential or vector:
                rotation = rate**2 * distance * cos
            if potential:
                output[0][part] = (
                    v * sums[0].sum(axis=-1) + 0.5 * rotation * distance * cos
                )
            if vector:
                g = v / distance
                output[1][part] = -g * (sums[0] * n).sum(axis=-1) + rotation * cos
                output[2][part] = g * sums[1].sum(axis=-1) - rotation * np.sin(lat)
                output[3][part] = g * sums[2].sum(axis=-1)
            if radial:
                output[4][part] = (
                    v / distance / distance * (sums[0] * n * (n + 1)).sum(axis=-1)
                    + (rate * cos) ** 2
                )
    units = (_POT, _ACCEL, _ACCEL, _ACCEL, u.s**-2)
    return SelectedHarmonicField(
        *(
            None if values is None else values.reshape(r.shape) * unit
            for values, unit in zip(output, units, strict=True)
        )
    )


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


def _parameters(
    coefficients, gm, reference_radius, omega, block_size, *, extended_degree=False
):
    if not isinstance(coefficients, Harmonics):
        raise TypeError("Expected real harmonic coefficients")
    if extended_degree:
        _physical_band(coefficients.degree, omega)
    else:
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
    quantities=None,
    extended_degree=False,
):
    r"""Evaluate an exterior gravitational potential and its gradient.

    Parameters
    ----------
    coefficients : thegeodesy.numerics.Harmonics
        Dimensionless real coefficients through degree 2190 by default
        (3660 with the paired gravitational opt-in). The monopole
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
    quantities : sequence of str, optional
        Select any of 'potential', 'vector' and 'radial_second'. The
        second radial derivative holds the angles fixed. None preserves
        the original potential and vector result.
    extended_degree : bool, optional
        Explicit opt-in for paired gravitational fields through degree 3660.
        Only the supported potential, three acceleration components and
        second outward radial derivative are available. Omit omega,
        even if its value would be zero. The default is False. The flag
        does not extend grids, tensors, adjoints or other interfaces.

    Returns
    -------
    HarmonicField or SelectedHarmonicField
        Potential and outward, north and east acceleration, in site order.
        Explicit selection returns None for omitted quantities and includes
        the second outward radial derivative in s⁻² if requested.
        For the monopole the outward component is negative.

    Notes
    -----
    For angular degree sums :math:`Y_n` the potential is
    :math:`V=GM/r\sum_n(a/r)^nY_n`. Differentiation multiplies each
    term by :math:`-(n+1)/r` for the first radial derivative and by
    :math:`(n+1)(n+2)/r^2` for the second. The optional centrifugal
    potential :math:`\omega^2 r^2 \cos^2\phi/2` contributes
    :math:`\omega^2 \cos^2\phi` to the second derivative. Evaluation below
    the reference radius continues the finite expansion without testing
    physical convergence. High-degree paired evaluations and extreme radial
    scales combine binary exponents with coefficients and differentiated
    physical weights before restoring the result. The ordinary low-degree
    path is unchanged. Exponent alignment does not eliminate cancellation
    error. The opt-in always uses the scaled physical sums, even at
    low degree. See Barthelmes (2013), STR09/02, revised,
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
    >>> radial = harmonic_field(Harmonics([1],[0]), 0*u.deg, 0*u.deg,
    ...     6400*u.km, gm=4.096e14*u.m**3/u.s**2, reference_radius=6400*u.km,
    ...     quantities=("radial_second",))
    >>> float(radial.radial_second.m_as(u.s**-2))
    3.125e-06
    >>> radial.potential is None
    True
    >>> extended = harmonic_field(Harmonics([1],[0]), 0*u.deg, 0*u.deg,
    ...     2*u.m, gm=4*u.m**3/u.s**2, reference_radius=2*u.m,
    ...     quantities=("radial_second",), extended_degree=True)
    >>> float(extended.radial_second.m_as(u.s**-2))
    1.0
    """
    if type(extended_degree) is not bool:
        raise TypeError("Expected a boolean extended_degree flag")
    if extended_degree:
        # Only inspect options and scalars until the supported scope is known.
        requested = _quantity_names(
            ("potential", "vector") if quantities is None else quantities
        )
        mass, a, rate = _parameters(
            coefficients,
            gm,
            reference_radius,
            omega,
            block_size,
            extended_degree=True,
        )
        phi, lam, r = _coordinates(latitude, longitude, radius)
        selected = _selected(
            coefficients, phi, lam, r, mass, a, rate, block_size, requested, True
        )
        return HarmonicField(*selected[:4]) if quantities is None else selected
    mass, a, rate = _parameters(coefficients, gm, reference_radius, omega, block_size)
    phi, lam, r = _coordinates(latitude, longitude, radius)
    degree = coefficients.degree
    bits = _coefficient_bits(coefficients)
    # If squaring the rate can overflow or become subnormal, project
    # onto the equatorial plane before forming centrifugal products.
    scaled = (rate != 0 and not 2.0**-511 <= rate < 2.0**512) or any(
        _needs_scaled_weights(
            degree,
            a,
            distance,
            mass,
            latitude=lat,
            longitude=lon,
            coefficient_bits=bits,
        )
        for _, lat, lon, distance in _points(phi, lam, r, 65536)
    )
    if quantities is not None or scaled:
        requested = _quantity_names(
            ("potential", "vector") if quantities is None else quantities
        )
        selected = _selected(
            coefficients, phi, lam, r, mass, a, rate, block_size, requested, scaled
        )
        return HarmonicField(*selected[:4]) if quantities is None else selected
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
