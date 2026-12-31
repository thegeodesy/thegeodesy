"""Exterior harmonics at broadcast coordinates or identified, dated sites."""

from dataclasses import dataclass

import numpy as np

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import (
    FieldGrid,
    FieldSites,
    ScalarDerivatives,
    ScalarSamples,
    VectorSamples,
)

from ._harmonics import HarmonicField, SelectedHarmonicField, harmonic_field
from ._normal import _ACCEL, _latitude, _values
from ._observations import harmonic_observables
from ._tensor import spherical_frame


@dataclass(frozen=True, slots=True, eq=False)
class HarmonicEvaluation:
    """Nominal field and geocentric coordinates in broadcast order.

    Latitude and east longitude are in radians and radius is in metres.
    The field includes rotation only when an angular speed was supplied.
    """

    latitude: u.Quantity
    longitude: u.Quantity
    radius: u.Quantity
    omega: u.Quantity | None
    field: HarmonicField | SelectedHarmonicField

    @property
    def cartesian(self):
        """Body-fixed acceleration in m/s² with x, y, z on the final axis."""
        if self.field.outward is None:
            raise ValueError("Vector was not requested")
        frame = spherical_frame(self.latitude, self.longitude)
        components = (self.field.outward, self.field.north, self.field.east)
        local = np.stack([v.m_as(_ACCEL) for v in components], axis=-1)
        # Rows are outward, north and east, a left-handed triad.
        return np.einsum("...ji,...j->...i", frame, local) * _ACCEL

    @property
    def latitude_derivative(self):
        """Potential derivative along the meridian in m²/s² per radian."""
        if self.field.north is None:
            raise ValueError("Vector was not requested")
        return self.radius * self.field.north / u.rad

    @property
    def longitude_derivative(self):
        """Potential derivative in m²/s² per radian, zero on the axis."""
        if self.field.east is None:
            raise ValueError("Vector was not requested")
        phi = self.latitude.m_as(u.rad)
        cos = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
        return self.radius * self.field.east * cos / u.rad


def evaluate_harmonics(
    coefficients,
    latitude,
    longitude=None,
    radius=None,
    *,
    gm,
    reference_radius,
    omega=None,
    block_size=64,
    quantities=None,
    sample_count=None,
):
    """Evaluate a nominal exterior series on broadcast coordinates or a grid.

    Parameters
    ----------
    coefficients : Harmonics
        Fully normalised real coefficients in the body-fixed axes.
    latitude : pint.Quantity or FieldGrid
        Geocentric latitude in [-90, 90] degrees in angular units, or a
        labelled grid of geodetic coordinates on its reference ellipsoid.
        For a grid omit longitude and radius.
    longitude : pint.Quantity, optional
        East longitude in angular units. Required with geocentric latitude.
        Longitude fixes the meridian at a pole.
    radius : pint.Quantity, optional
        Positive distance from the origin. Equal-length vectors describe
        paired points. Use explicit singleton axes for a product grid.
    gm, reference_radius : pint.Quantity
        Positive scalar gravitational parameter and series radius in
        units compatible with m³/s² and metres.
    omega : pint.Quantity, optional
        Nonnegative scalar angular speed about z. Includes centrifugal
        potential and acceleration when supplied.
    block_size : int, optional
        Maximum sites per paired block or latitudes per ring block,
        default 64.
    quantities : sequence of str, optional
        Select quantities as for `harmonic_field`. Vector projections require
        the vector to be requested.
    sample_count : int, optional
        Grid-only full-circle node count for aligned crops. Irregular or
        varying-radius grids use paired blocks in original order.

    Returns
    -------
    HarmonicEvaluation or HarmonicGridEvaluation
        Coordinates, potential and spherical gradient as in
        `harmonic_field`, with Cartesian and angular projections. No
        convergence check is made below the reference radius.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, shapes, coordinates or model parameters.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> f = evaluate_harmonics(Harmonics([1],[0]),[0,90]*u.deg,
    ...     [0,30]*u.deg,6000*u.km,gm=3.6e14*u.m**3/u.s**2,
    ...     reference_radius=6000*u.km)
    >>> f.cartesian.shape
    (2, 3)
    >>> from thegeodesy.geometry import Ellipsoid
    >>> grid = FieldGrid([0]*u.deg, [0,180]*u.deg, 0*u.m,
    ...                  Ellipsoid("sphere", "Earth", 2*u.m, 0), "F",
    ...                  column_labels=("first", "second"))
    >>> result = evaluate_harmonics(Harmonics([1],[0]), grid,
    ...                             gm=4*u.m**3/u.s**2, reference_radius=2*u.m)
    >>> result.support.column_labels, result.field.outward.magnitude.tolist()
    (('first', 'second'), [[-1.0, -1.0]])
    """
    if isinstance(latitude, FieldGrid):
        if longitude is not None or radius is not None:
            raise ValueError("A FieldGrid already defines the coordinates")
        return _evaluate_grid(
            coefficients,
            latitude,
            gm=gm,
            reference_radius=reference_radius,
            omega=omega,
            block_size=block_size,
            quantities=quantities,
            sample_count=sample_count,
        )
    if sample_count is not None:
        raise ValueError("sample_count requires a FieldGrid")
    phi, lam, r = np.broadcast_arrays(
        _latitude(latitude), _values(longitude, u.rad), _values(radius, u.m)
    )
    angles = (phi * u.rad, lam * u.rad, r * u.m)
    field = harmonic_field(
        coefficients,
        *angles,
        gm=gm,
        reference_radius=reference_radius,
        omega=omega,
        block_size=block_size,
        quantities=quantities,
    )
    return HarmonicEvaluation(*angles, omega, field)


@dataclass(frozen=True, slots=True, eq=False)
class HarmonicSamples:
    """Dated harmonic potential, Cartesian gradient and two accelerations.

    The field carries potential in m²/s² and Cartesian components in m/s².
    Inward radial acceleration is signed. Magnitude is the nonnegative
    acceleration norm. Both observation vectors use m/s² and site order.
    """

    field: ScalarDerivatives
    inward: ObservationVector
    magnitude: ObservationVector


def sample_harmonics(
    coefficients,
    sites,
    *,
    body,
    gm,
    reference_radius,
    omega=None,
    coefficient_modes=(),
    block_size=64,
):
    """Propagate an exterior model to identified body-fixed sites.

    Parameters
    ----------
    coefficients : Harmonics
        Fully normalised real coefficients in the sites' Cartesian axes.
    sites : FieldSites
        Dated positions. The static model uses the same parameters at
        every coordinate epoch.
    body : str
        Central body of the model. Must match the sites.
    gm : Quantity or pint.Quantity
        Positive scalar gravitational parameter in units of m³/s².
    reference_radius : pint.Quantity
        Exact positive series radius in length units.
    omega : pint.Quantity, optional
        Exact nonnegative angular speed about z in angle per time.
        Supply to include centrifugal acceleration once.
    coefficient_modes : iterable of pairs, optional
        Harmonic perturbations with zero-mean scalar dimensionless
        measurements, as in `harmonic_observables`.
    block_size : int, optional
        Maximum sites per synthesis block, default 64.

    Returns
    -------
    HarmonicSamples
        All outputs share signed first-order responses to position,
        GM and specified coefficient modes. The spatial Hessian is used
        to propagate position errors. Its own uncertainty would require
        third derivatives, so the sampled Hessian remains unavailable.

    Raises
    ------
    TypeError, ValueError
        For incompatible body, inputs or zero acceleration magnitude.
    """
    if not isinstance(sites, FieldSites) or sites.body != body:
        raise ValueError("Sites and model must identify the same body")
    data = harmonic_observables(
        coefficients,
        sites.xyz,
        gm=gm,
        reference_radius=reference_radius,
        omega=omega,
        coefficient_modes=coefficient_modes,
        block_size=block_size,
    )
    potential, inward, norm, *cartesian = (
        ObservationVector(sites.ids, q) for q in data
    )
    field = ScalarDerivatives(
        ScalarSamples(sites, potential),
        VectorSamples(sites, tuple(cartesian), sites.frame),
    )
    return HarmonicSamples(field, inward, norm)


@dataclass(frozen=True, slots=True, eq=False)
class HarmonicRingEvaluation(HarmonicEvaluation):
    """Harmonic grid with geodetic coordinates and signed normal tilt."""

    geodetic_latitude: u.Quantity
    height: u.Quantity
    tilt: u.Quantity

    @property
    def normal_components(self):
        """Return outward-normal, geodetic north and east acceleration (m/s²)."""
        angle = self.tilt.m_as(u.rad)
        c, s = np.cos(angle), np.sin(angle)
        field = self.field
        if field.outward is None:
            raise ValueError("Vector was not requested")
        return (
            c * field.outward + s * field.north,
            -s * field.outward + c * field.north,
            field.east,
        )


def _scaled_ring_orders(coefficients, latitude, radius, mass, a, orders):
    """Combine binary scales before restoring each physical Fourier term."""
    from thegeodesy.numerics._legendre import _extended_rows
    from thegeodesy.numerics._transforms import _weighted_orders

    from ._scaled_weights import _degree_weights, _multiply

    rows = _extended_rows(coefficients.degree, latitude, gradient=True, scaled=True)
    weights = _degree_weights(coefficients.degree, radius, mass, a)
    start = 0
    for (n, p, d, e), (v, g, rr) in zip(rows, weights, strict=True):
        stop = start + n + 1
        c, s = coefficients.cosine[start:stop], coefficients.sine[start:stop]
        start = stop
        if not (np.any(c) or np.any(s)):
            continue
        radial = _multiply(g, np.frexp(-(n + 1.0)))
        for j, (basis, weight) in enumerate(
            ((p, v), (p, radial), (d, g), (e, g), (p, rr))
        ):
            cosine, sine = (s, -c) if j == 3 else (c, s)
            orders[j, :, : n + 1] += _weighted_orders(
                basis[0], cosine, sine, weight[0], basis[1] + weight[1]
            )


def evaluate_harmonic_rings(
    coefficients,
    latitude,
    longitude,
    height,
    *,
    ellipsoid,
    gm,
    reference_radius,
    omega=None,
    block_size=64,
    sample_count=None,
):
    r"""Evaluate physical gravity on constant-height ellipsoidal longitude rings.

    Parameters
    ----------
    coefficients : Harmonics
        Canonical exterior potential coefficients through degree 2190.
    latitude, longitude : pint.Quantity
        Vectors of geodetic latitude and east longitude, in angular units.
        Longitudes must describe a complete equally spaced circle (optionally
        with a repeated seam), or an aligned crop with explicit sample_count.
    height : pint.Quantity
        Scalar height or one height per latitude. Heights are signed metres
        along the ellipsoid normal. No varying height within a ring is
        accepted, and no rounding is used to group radii.
    ellipsoid : Ellipsoid
        Reference geometry for the grid, independent of the harmonic radius.
    gm, reference_radius : pint.Quantity
        Positive scalar gravitational parameter (m³/s²) and series radius
        (m), independent of the reference ellipsoid.
    omega : pint.Quantity, optional
        Nonnegative angular speed (rad/s) about the polar axis. If given,
        include the centrifugal potential, acceleration and curvature.
    block_size : int, optional
        Maximum simultaneous latitude rings, default 64.
    sample_count : int, optional
        Full-circle node count, as in longitude_synthesis. Complete circles
        may be underresolved; samples are evaluations, not an inverse.

    Returns
    -------
    HarmonicRingEvaluation
        Latitude rows and longitude columns in supplied order. Contains
        potential (m²/s²), outward, north and east acceleration (m/s²)
        and radial curvature (s⁻²), with Cartesian and ellipsoid-normal
        component projections. Coordinates retain the actual geometry.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, invalid grid geometry or model parameters.
    FloatingPointError
        If the physical Fourier terms or their sums overflow.

    Notes
    -----
    Each latitude has a single geocentric radius by axial symmetry.
    For degree :math:`n`, radius :math:`r` and series radius :math:`a`,
    multiply the angular potential by :math:`(GM/r)(a/r)^n`. Its first
    and second radial derivatives introduce factors :math:`-(n+1)/r`
    and :math:`(n+1)(n+2)/r^2`. Divide angular gradients by radius.
    The same field conventions as :func:`harmonic_field` apply.
    Angular basis rows are streamed once per strip and accumulated into
    Fourier orders with the physical degree weights. The longitude phase
    and polar meridian follow the general angular synthesis conventions.
    At high degree or extreme scales combine binary exponents before
    forming each physical Fourier term. Individual terms and accumulated
    orders must fit in binary64. Cancellation can still reduce precision.
    Evaluating below the series radius does not test physical convergence.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.numerics import Harmonics
    >>> earth = Ellipsoid("sphere", "Earth", 2*u.m, 0)
    >>> result = evaluate_harmonic_rings(Harmonics([1], [0]), [0]*u.deg,
    ...     [0,180]*u.deg, 0*u.m, ellipsoid=earth, gm=4*u.m**3/u.s**2,
    ...     reference_radius=2*u.m)
    >>> result.field.outward.magnitude.tolist()
    [[-1.0, -1.0]]
    """
    from thegeodesy.geometry import geodetic_to_geocentric
    from thegeodesy.numerics import longitude_count, longitude_synthesis
    from thegeodesy.numerics._legendre import _rows
    from thegeodesy.numerics._longitude import _sampling_count
    from thegeodesy.numerics._transforms import _weighted_orders

    from ._harmonics import _parameters, _powers
    from ._normal import _POT
    from ._scaled_weights import _coefficient_bits, _needs_scaled_weights

    mass, a, rate = _parameters(coefficients, gm, reference_radius, omega, block_size)
    phi, lam, h = _latitude(latitude), _values(longitude, u.rad), _values(height, u.m)
    if phi.ndim != 1 or not phi.size or h.shape not in ((), phi.shape):
        raise ValueError("Supply latitude rings and scalar or per-ring heights")
    count = (
        longitude_count(lam)
        if sample_count is None
        else _sampling_count(lam, sample_count)
    )
    h = np.broadcast_to(h, phi.shape)
    geometry = geodetic_to_geocentric(
        phi * u.rad, 0 * u.rad, h * u.m, ellipsoid=ellipsoid
    )
    psi, radius = geometry.latitude.m_as(u.rad), geometry.radius.m_as(u.m)
    scaled = _needs_scaled_weights(
        coefficients.degree,
        a,
        radius,
        mass,
        latitude=psi,
        coefficient_bits=_coefficient_bits(coefficients),
    )
    out = np.empty((5, phi.size, lam.size))
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for first in range(0, len(phi), int(block_size)):
            part = slice(first, first + int(block_size))
            r = radius[part]
            orders = np.zeros((5, len(r), coefficients.degree + 1), dtype=complex)
            if scaled:
                _scaled_ring_orders(coefficients, psi[part], r, mass, a, orders)
            else:
                weight = _powers(coefficients.degree, a, r)
                v, g = mass / r, mass / r / r
                start = 0
                for n, p, d, e in _rows(coefficients.degree, psi[part], gradient=True):
                    stop = start + n + 1
                    c, s = (
                        coefficients.cosine[start:stop],
                        coefficients.sine[start:stop],
                    )
                    val = _weighted_orders(p, c, s, weight[:, n, None])
                    orders[0, :, : n + 1] += v[:, None] * val
                    orders[1, :, : n + 1] -= (n + 1) * g[:, None] * val
                    orders[2, :, : n + 1] += g[:, None] * _weighted_orders(
                        d, c, s, weight[:, n, None]
                    )
                    orders[3, :, : n + 1] += g[:, None] * _weighted_orders(
                        e, s, -c, weight[:, n, None]
                    )
                    orders[4, :, : n + 1] += ((n + 1) * (n + 2) * g / r)[:, None] * val
                    start = stop
            # Positive orders are halved for real Fourier synthesis. Lift
            # tiny rings by a power of two so this cannot erase a nonzero
            # subnormal. Scale each component and ring independently.
            peak = np.maximum(
                abs(orders.real).max(axis=-1), abs(orders.imag).max(axis=-1)
            )
            tiny = (peak > 0) & (peak < np.finfo(float).tiny * 2)
            if tiny.any():
                orders[tiny] *= 2.0**64
            orders[..., 1:] *= 0.5
            values = longitude_synthesis(orders, lam, sample_count=count)
            if tiny.any():
                values[tiny] *= 2.0**-64
            out[:, part] = values
            cos = np.where(abs(psi[part]) == np.pi / 2, 0.0, np.cos(psi[part]))
            frequency = rate * cos
            speed = frequency * r
            out[0, part] += (0.5 * speed * speed)[:, None]
            out[1, part] += (frequency * speed)[:, None]
            out[2, part] -= (speed * (rate * np.sin(psi[part])))[:, None]
            out[4, part] += (frequency**2)[:, None]
    shape = (phi.size, lam.size)

    def grid(x):
        return np.broadcast_to(x[:, None], shape)

    field = SelectedHarmonicField(
        out[0] * _POT, *(v * _ACCEL for v in out[1:4]), out[4] / u.s**2
    )
    return HarmonicRingEvaluation(
        grid(psi) * u.rad,
        np.broadcast_to(lam, shape) * u.rad,
        grid(radius) * u.m,
        omega,
        field,
        grid(phi) * u.rad,
        grid(h) * u.m,
        grid(geometry.tilt.m_as(u.rad)) * u.rad,
    )


@dataclass(frozen=True, slots=True, eq=False)
class HarmonicGridEvaluation(HarmonicRingEvaluation):
    """Physical field on its native labelled support, with a dispatch indicator."""

    support: FieldGrid
    used_rings: bool

    @property
    def mask(self):
        """Excluded nodes in original row and column order."""
        return self.support.mask


def _evaluate_grid(
    coefficients,
    support,
    *,
    gm,
    reference_radius,
    omega,
    block_size,
    quantities,
    sample_count,
):
    from thegeodesy.geometry import geodetic_to_geocentric
    from thegeodesy.geometry._position import _latitude as _geodetic_latitude
    from thegeodesy.numerics._coefficients import _degree
    from thegeodesy.numerics._longitude import _sampling_count

    from ._harmonics import _points

    if not _degree(block_size):
        raise ValueError("Block size must be positive")
    if sample_count is not None and not _degree(sample_count):
        raise ValueError("sample_count must be positive")
    # As in FieldGrid, check the pole in the supplied angular unit.
    phi = _geodetic_latitude(support.latitude)
    lon = _values(support.longitude, u.rad)
    h = _values(support.height, u.m)
    if h.ndim == 1:
        h = h[:, None]
    h = np.broadcast_to(h, support.shape)
    kw = dict(
        gm=gm, reference_radius=reference_radius, omega=omega, block_size=block_size
    )
    # Validate selection independently of dispatch, matching harmonic_field.
    # Selective requests that omit either potential or vector use the paired
    # path rather than computing unrequested physical quantities.
    complete = quantities is None
    if isinstance(quantities, (tuple, list)) and len(quantities) == 3:
        complete = all(isinstance(name, str) for name in quantities) and set(
            quantities
        ) == {"potential", "vector", "radial_second"}
    if phi.ndim == 1:
        # Require exact equality of the converted heights in each row.
        # Also compare input magnitudes to avoid accidental grouping after
        # unit conversion rounding, even if the radii coincide in binary64.
        raw = np.asarray(support.height.magnitude)
        constant = (
            raw.ndim < 2
            or raw.shape[1] == 1
            or (np.all(raw == raw[:, :1]) and np.all(h == h[:, :1]))
        )
        reverse = len(lon) > 1 and np.all(np.diff(lon) < 0)
        ordered = lon[::-1] if reverse else lon
        try:
            count = _sampling_count(ordered, sample_count)
        except ValueError:
            aligned = False
        else:
            # The Fourier sampler allows a small alignment tolerance.
            # For labelled coordinates use paired evaluation if the shift
            # exceeds roundoff in the origin, spacing and unit conversion.
            offset = 2 * np.pi / count * np.arange(len(ordered))
            scale = np.maximum(1.0, abs(ordered[0]) + offset)
            aligned = np.all(
                abs((ordered - ordered[0]) - offset) <= 8 * np.finfo(float).eps * scale
            )
        if complete and constant and aligned:
            try:
                rings = evaluate_harmonic_rings(
                    coefficients,
                    phi * u.rad,
                    ordered * u.rad,
                    h[:, 0] * u.m,
                    ellipsoid=support.ellipsoid,
                    sample_count=sample_count,
                    **kw,
                )
            except FloatingPointError:
                # All five Fourier components are formed by the ring kernel;
                # a representable paired result may still exist.
                pass
            else:

                def restore(q):
                    return q[:, ::-1] if reverse else q

                field = SelectedHarmonicField(*(restore(q) for q in rings.field))
                if quantities is None:
                    field = HarmonicField(*field[:4])
                return HarmonicGridEvaluation(
                    restore(rings.latitude),
                    restore(rings.longitude),
                    restore(rings.radius),
                    omega,
                    field,
                    restore(rings.geodetic_latitude),
                    restore(rings.height),
                    restore(rings.tilt),
                    support,
                    True,
                )
        phi, lon = np.broadcast_arrays(phi[:, None], lon[None, :])
    # Keep only output coordinates at full grid size. Transform irregular
    # nodes in bounded blocks before the paired recurrence so its scale
    # selection is consistent across all blocks.
    psi, radius, tilt = np.empty((3, *support.shape))
    for part, lat, lam, height in _points(phi, lon, h, block_size):
        coordinates = geodetic_to_geocentric(
            lat * u.rad, lam * u.rad, height * u.m, ellipsoid=support.ellipsoid
        )
        psi.flat[part] = coordinates.latitude.m_as(u.rad)
        radius.flat[part] = coordinates.radius.m_as(u.m)
        tilt.flat[part] = coordinates.tilt.m_as(u.rad)
    angles = (u.Quantity(psi, u.rad), u.Quantity(lon, u.rad), u.Quantity(radius, u.m))
    field = harmonic_field(coefficients, *angles, quantities=quantities, **kw)
    return HarmonicGridEvaluation(
        *angles,
        omega,
        field,
        u.Quantity(phi, u.rad),
        u.Quantity(h, u.m),
        u.Quantity(tilt, u.rad),
        support,
        False,
    )
