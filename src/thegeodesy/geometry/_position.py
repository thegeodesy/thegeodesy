"""Body-fixed point coordinates and their local first derivatives."""

from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple

import erfa
import numpy as np
from scipy.optimize import brentq

from thegeodesy.metrology import Quantity, magnitude_in, propagate, u
from thegeodesy.referencing import Epoch

from ._confocal import Confocal, ConfocalMetric, _axis_squared, _frame


def _label(value):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Expected a nonempty label without outer whitespace")
    return value


def _measurement(value, unit, shape=()):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity):
        raise TypeError("Supply a measurement with units")
    if value.nominal.shape != shape:
        raise ValueError(f"Expected coordinate shape {shape}")
    return value.to(unit)


@dataclass(frozen=True, slots=True, init=False)
class Ellipsoid:
    """Define an exact, rotationally symmetric reference surface.

    Parameters
    ----------
    name, body : str
        Surface and central body identifiers.
    semi_major_axis : pint.Quantity
        Positive equatorial radius with length units.
    flattening : float
        Geometric flattening (a - b)/a in [0, 1). Zero denotes a sphere.

    Raises
    ------
    ValueError, TypeError
        For invalid labels, non-scalar dimensions or an invalid surface.
    """

    name: str
    body: str
    _radius: float
    flattening: float

    def __init__(self, name, body, semi_major_axis, flattening):
        radius = magnitude_in(semi_major_axis, u.m)
        if np.ndim(radius) or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Expected a positive scalar semi-major axis")
        if (
            not isinstance(flattening, Real)
            or isinstance(flattening, bool)
            or not 0 <= flattening < 1
        ):
            raise ValueError("Expected flattening in [0, 1)")
        object.__setattr__(self, "name", _label(name))
        object.__setattr__(self, "body", _label(body))
        object.__setattr__(self, "_radius", float(radius))
        object.__setattr__(self, "flattening", float(flattening))

    @property
    def semi_major_axis(self):
        """Equatorial radius in metres."""
        return self._radius * u.m

    @property
    def eccentricity_squared(self):
        """First eccentricity squared, f (2 - f)."""
        return self.flattening * (2 - self.flattening)

    @property
    def semi_minor_axis(self):
        """Polar radius b = a(1 - f) in metres."""
        return self._radius * (1 - self.flattening) * u.m

    @property
    def linear_eccentricity(self):
        """Focal distance from the centre, a e, in metres."""
        return self._radius * np.sqrt(self.eccentricity_squared) * u.m

    @property
    def second_eccentricity_squared(self):
        """Squared ratio of the linear eccentricity to the polar radius."""
        return self.eccentricity_squared / (1 - self.flattening) ** 2

    @property
    def surface_area(self):
        """Area of the entire reference surface in square metres.

        Integrate the surface of revolution of (a cos β, b sin β)
        over parametric latitude β. The factor atanh(e)/e tends to
        one on a sphere. Evaluate atanh(e) as asinh(a e/b) so a
        rounded eccentricity of one remains regular for b > 0.
        """
        ratio = 1 - self.flattening
        e = np.sqrt(self.eccentricity_squared)
        factor = np.arcsinh(e / ratio) / e if e else 1.0
        return 2 * np.pi * self._radius**2 * (1 + ratio**2 * factor) * u.m**2

    @property
    def volume(self):
        """Enclosed volume 4π a² b/3 in cubic metres."""
        return (4 * np.pi / 3) * self.semi_major_axis**2 * self.semi_minor_axis

    @property
    def authalic_radius(self):
        """Radius of the sphere of equal area in metres."""
        return np.sqrt(self.surface_area / (4 * np.pi))

    @property
    def volumetric_radius(self):
        """Radius of the sphere of equal volume in metres."""
        return self.semi_major_axis * np.cbrt(1 - self.flattening)

    @property
    def mean_radius(self):
        """Arithmetic mean of the three semi-axes in metres."""
        return self.semi_major_axis * (1 - self.flattening / 3)

    def curvature_radii(self, latitude):
        """Return meridian and prime vertical radii on the reference surface.

        Parameters
        ----------
        latitude : pint.Quantity
            Geodetic latitude in angular units within ±90°, scalar or array.

        Returns
        -------
        CurvatureRadii
            Principal radii M and N in metres, each with the input shape.

        Raises
        ------
        TypeError, ValueError
            For missing angular units, masked or invalid latitudes.

        Notes
        -----
        Differentiating the surface point along the meridian and
        the parallel gives scale factors M and N cos φ. With
        d = cos²φ + (b/a)² sin²φ, N = a/√d and M = N (b/a)²/d.
        At either pole M = N = a²/b.

        Examples
        --------
        >>> from thegeodesy import u
        >>> globe = Ellipsoid("demo", "Earth", 6000*u.km, 0)
        >>> float(globe.curvature_radii(30*u.deg).meridian.m_as(u.km))
        6000.0
        """
        m, n = _radii(self, _latitude(latitude))
        return CurvatureRadii(m * u.m, n * u.m)


class CurvatureRadii(NamedTuple):
    """Meridian and prime vertical radii of curvature in metres."""

    meridian: u.Quantity
    prime_vertical: u.Quantity

    @property
    def mean_curvature(self):
        """Positive mean curvature (1/M + 1/N)/2 in reciprocal metres."""
        return (1 / self.meridian + 1 / self.prime_vertical) / 2

    @property
    def gaussian_curvature(self):
        """Gaussian curvature 1/(M N) in reciprocal square metres."""
        return 1 / (self.meridian * self.prime_vertical)


def _exact(value, unit):
    """Check real, finite and unmasked inputs before changing units."""
    if not isinstance(value, u.Quantity):
        raise TypeError("Supply a quantity with explicit units")
    x = value.magnitude
    if np.ma.is_masked(x) or np.asarray(x).dtype.kind not in "iuf":
        raise ValueError("Expected real unmasked values")
    result = np.asarray(magnitude_in(value.astype(float), unit))
    if not np.isfinite(result).all():
        raise ValueError("Expected finite values")
    return result


def _latitude(value):
    phi = _exact(value, u.rad)
    # An exact quarter turn in arcminutes or gradians can convert
    # one ulp past the pole. Test the boundary in the supplied unit.
    limit = (0.25 * u.rev).m_as(value.units)
    raw = np.asarray(value.magnitude, dtype=float)
    if np.any(abs(raw) > limit):
        raise ValueError("Latitude must be within ±90 degrees")
    return np.where(abs(raw) == limit, np.copysign(np.pi / 2, phi), phi)


class Geodetic(NamedTuple):
    """Geodetic latitude, east longitude (rad) and ellipsoidal height (m)."""

    latitude: Quantity
    longitude: Quantity
    height: Quantity


class Spherical(NamedTuple):
    """Geocentric latitude, east longitude (rad) and radius (m)."""

    latitude: Quantity
    longitude: Quantity
    radius: Quantity


def _sincos(angle):
    # Keep the exact zeros of cardinal directions. An arbitrarily small
    # non-zero term can otherwise carry an unknown uncertainty.
    if angle == 0:
        return 0.0, 1.0
    if abs(angle) == np.pi:
        return 0.0, -1.0
    if abs(angle) == np.pi / 2:
        return np.sign(angle), 0.0
    return np.sin(angle), np.cos(angle)


def _basis(phi, lam):
    """Columns are north, east and up, with exact zeros at the poles."""
    s, c = _sincos(phi)
    y, x = _sincos(lam)
    return np.array([[-s * x, -y, c * x], [-s * y, x, c * y], [c, 0, s]])


def _radii(ellipsoid, phi):
    ratio = (1 - ellipsoid.flattening) ** 2
    cos = np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
    d = cos**2 + ratio * np.sin(phi) ** 2 if ellipsoid.flattening else np.ones_like(phi)
    n = ellipsoid._radius / np.sqrt(d)
    return n * ratio / d, n


def _scales(ellipsoid, phi, height):
    """Meridional and prime vertical radii, including the specified height."""
    m, n = _radii(ellipsoid, phi)
    return np.array([m + height, n + height, 1])


def _normal_coordinates(ell, xyz):
    """Refine an inaccurate inverse by solving for the surface normal."""
    x, y, z = xyz
    rho = np.hypot(x, y)
    lam = np.arctan2(y, x) if rho else 0.0

    def north_residual(phi):
        if phi == 0:
            return abs(z)
        if phi == np.pi / 2:
            return -rho
        surface = erfa.gd2gce(ell._radius, ell.flattening, 0, phi, 0)
        return (abs(z) - surface[2]) * np.cos(phi) - (rho - surface[0]) * np.sin(phi)

    phi = np.copysign(brentq(north_residual, 0, np.pi / 2, xtol=1e-16), z)
    surface = erfa.gd2gce(ell._radius, ell.flattening, lam, phi, 0)
    return lam, phi, (xyz - surface) @ _basis(phi, lam)[:, 2]


@dataclass(frozen=True, slots=True, eq=False)
class Position:
    """Locate a point in a right-handed, body-fixed Cartesian frame.

    Parameters
    ----------
    xyz : Quantity or pint.Quantity
        Three lengths. X points to the prime meridian at the equator,
        Y to 90 degrees east and Z to the north pole. Stored in metres.
        Bare Pint inputs are exact. A measurement retains its signed
        source responses, including unknown uncertainty.
    ellipsoid : Ellipsoid
        Reference surface and body for this frame.
    frame : str
        Named frame realisation. Conversion between representations
        leaves the frame and coordinate epoch unchanged.
    epoch : Epoch
        Scalar coordinate epoch. Observation times are separate.

    Raises
    ------
    TypeError, ValueError
        For missing units, an invalid frame, shape or epoch, or the origin.

    Notes
    -----
    Angular inputs require explicit units. Longitudes increase eastwards.
    Reverse conversions return principal longitudes in radians. Along the
    rotation axis longitude is set to zero for an exact horizontal position.
    An uncertain horizontal position there has no regular angular Jacobian.

    The forward geodetic Jacobian has north, east and up columns scaled
    by M + h, (N + h) cos(latitude) and 1, with M and N the meridional
    and prime vertical radii of curvature. The inverse uses the transposed
    orthonormal basis and reciprocal scales. Uncertainty is first order.
    If the ERFA inverse misses the point by more than round-off, solve
    for zero north component of the displacement from the surface. Its
    up component gives ellipsoidal height. Require h > -a (1 - f)² to
    stay outside the region of intersecting normals.

    References
    ----------
    ERFA, eraGd2gce and eraGc2gde, https://github.com/liberfa/erfa
    Fukushima (2006), Transformation from Cartesian to geodetic coordinates
    accelerated by Halley's method, Journal of Geodesy 79, 689-693.

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.geometry import Ellipsoid, Position
    >>> from thegeodesy.referencing import Epoch
    >>> globe = Ellipsoid("sphere", "Earth", 6371*u.km, 0)
    >>> p = Position.from_geodetic(0*u.deg, 0*u.deg, 10*u.m,
    ...     ellipsoid=globe, frame="local", epoch=Epoch(2451545, scale="tt"))
    >>> p.xyz.nominal.m_as(u.m).tolist()
    [6371010.0, 0.0, 0.0]
    """

    xyz: Quantity
    ellipsoid: Ellipsoid
    frame: str
    epoch: Epoch

    def __post_init__(self):
        if not isinstance(self.ellipsoid, Ellipsoid):
            raise TypeError("Expected an Ellipsoid")
        if not isinstance(self.epoch, Epoch) or self.epoch.shape:
            raise ValueError("Expected a scalar coordinate epoch")
        _label(self.frame)
        xyz = _measurement(self.xyz, u.m, (3,))
        if not xyz.nominal.magnitude.any():
            raise ValueError("The origin has no radial direction")
        object.__setattr__(self, "xyz", xyz)

    @classmethod
    def from_geodetic(cls, latitude, longitude, height, *, ellipsoid, frame, epoch):
        """Locate a point using geodetic angles and ellipsoidal height.

        Give scalar, unit-bearing latitude in [-90, 90] degrees, east
        longitude and signed length along the outward ellipsoid normal.
        A height above a local mark needs a separate tie to the ellipsoid.
        See `Position` for frame and epoch. Returns a Cartesian position.
        Invalid latitudes and heights inside the non-unique normal region
        raise ValueError.
        """
        return cls._forward(latitude, longitude, height, ellipsoid, frame, epoch, False)

    @classmethod
    def from_spherical(cls, latitude, longitude, radius, *, ellipsoid, frame, epoch):
        """Locate a point using geocentric latitude, east longitude and radius.

        Give scalar angles with units and a length from the body centre.
        Latitude outside [-90, 90] degrees or nonpositive radius raises
        ValueError. See `Position` for frame and epoch. Returns a Cartesian
        position, independent of the flattening of the reference surface.
        """
        return cls._forward(latitude, longitude, radius, ellipsoid, frame, epoch, True)

    @classmethod
    def from_confocal(cls, latitude, longitude, axis, *, ellipsoid, frame, epoch):
        """Locate a point by ellipsoidal-harmonic coordinates.

        Parameters
        ----------
        latitude, longitude : Quantity or pint.Quantity
            Scalar reduced latitude β within ±90° and east longitude λ.
        axis : Quantity or pint.Quantity
            Positive polar semi-axis v of the spheroid through the point.
        ellipsoid, frame, epoch
            As for Position. The fixed linear eccentricity E belongs to
            the reference ellipsoid.

        Returns
        -------
        Position
            Dated Cartesian position with first-order signed responses.

        Raises
        ------
        ValueError, TypeError
            For an invalid surface, coordinate, epoch or frame.

        Notes
        -----
        Revolve the ellipse with horizontal radius sqrt(v²+E²) cos β
        and z = v sin β about the polar axis. The polar semi-axis is
        a length measured from the centre. It differs from height.

        Examples
        --------
        >>> from thegeodesy import u
        >>> from thegeodesy.referencing import Epoch
        >>> e = Ellipsoid("demo", "Earth", 5*u.km, 0.2)
        >>> p = Position.from_confocal(0*u.deg, 0*u.deg, 4*u.km,
        ...     ellipsoid=e, frame="F", epoch=Epoch(2451545, scale="tt"))
        >>> round(float(p.xyz.nominal.m_as(u.km)[0]), 6)
        5.0
        """
        if not isinstance(ellipsoid, Ellipsoid):
            raise TypeError("Expected an Ellipsoid")
        inputs = (
            _measurement(latitude, u.rad),
            _measurement(longitude, u.rad),
            _measurement(axis, u.m),
        )
        angle = latitude.nominal if isinstance(latitude, Quantity) else latitude
        beta = float(_latitude(angle))
        lon, v = (float(q.nominal.magnitude) for q in inputs[1:])
        if v <= 0:
            raise ValueError("Expected a positive polar axis")
        s, c = np.sin(beta), 0.0 if abs(beta) == np.pi / 2 else np.cos(beta)
        focal = ellipsoid.linear_eccentricity.m_as(u.m)
        basis, scales = _frame(s, c, lon, v, focal)
        rho = scales[1]
        xyz = np.array([rho * np.cos(lon), rho * np.sin(lon), v * s])
        if xyz[2] == 0 and min(rho, np.hypot(xyz[0], xyz[1])) <= focal:
            raise ValueError("The point rounds onto the focal disc")
        jac = basis.T * scales
        result = propagate(
            xyz * u.m, *((q, jac[:, i : i + 1]) for i, q in enumerate(inputs))
        )
        return cls(result, ellipsoid, frame, epoch)

    def _confocal(self):
        x, y, z = self.xyz.nominal.magnitude
        rho = np.hypot(x, y)
        focal = self.ellipsoid.linear_eccentricity.m_as(u.m)
        v = np.sqrt(_axis_squared(rho, z, focal * focal))
        if not np.isfinite(v) or v <= 0:
            raise ValueError("Cannot resolve a positive confocal axis")
        s, c = z / v, rho / np.hypot(v, focal)
        lon = np.arctan2(y, x) if rho else 0.0
        directions, scales = _frame(s, c, lon, v, focal)
        scales[1] = rho
        return (np.arctan2(s, c), lon, v), directions, scales

    @property
    def confocal(self):
        """Return reduced latitude, east longitude and polar axis with uncertainty.

        Solve rho²/(v² + E²) + z²/v² = 1 for the positive polar axis v,
        where rho is distance to the rotation axis. Reject the focal disc.
        On the rotation axis set longitude to zero for an exact horizontal
        location and reject singular angular uncertainties.
        """
        values, jac, scales = self._confocal()
        if not scales[1]:
            if any(matrix[:2].nnz for matrix in self.xyz.responses.values()):
                raise ValueError("Angular uncertainty is singular at a pole")
            jac[:2] = 0
            scales[1] = 1
        jac /= scales[:, None]
        return Confocal(
            *(
                propagate(v * unit, (self.xyz, jac[i : i + 1]))
                for i, (v, unit) in enumerate(
                    zip(values, (u.rad, u.rad, u.m), strict=True)
                )
            )
        )

    @property
    def confocal_metric(self):
        """Return the nominal confocal basis and scale factors at this point.

        The latitude scale is h = sqrt(v² + E² sin² β). Longitude
        has scale rho and the polar axis scale is h/sqrt(v² + E²).
        At a pole the zero meridian fixes the horizontal axes.
        The focal disc has no unique regular basis.
        """
        _, basis, scales = self._confocal()
        return ConfocalMetric(
            basis, scales[0] * u.m / u.rad, scales[1] * u.m / u.rad, float(scales[2])
        )

    @classmethod
    def _forward(cls, lat, lon, length, ellipsoid, frame, epoch, spherical):
        if not isinstance(ellipsoid, Ellipsoid):
            raise TypeError("Expected an Ellipsoid")
        args = (
            _measurement(lat, u.rad),
            _measurement(lon, u.rad),
            _measurement(length, u.m),
        )
        phi, lam, h = (float(q.nominal.magnitude) for q in args)
        if abs(phi) > np.pi / 2:
            raise ValueError("Latitude outside [-90, 90] degrees")
        basis = _basis(phi, lam)
        if spherical:
            if h <= 0:
                raise ValueError("Expected positive radius")
            xyz = h * basis[:, 2]
            scales = np.array([h, h, 1])
        else:
            if h <= -ellipsoid._radius * (1 - ellipsoid.flattening) ** 2:
                raise ValueError("Height outside the regular geodetic domain")
            xyz = erfa.gd2gce(ellipsoid._radius, ellipsoid.flattening, lam, phi, h)
            scales = _scales(ellipsoid, phi, h)
        if abs(phi) == np.pi / 2:
            xyz[:2] = 0
            scales[1] = 0
        else:
            scales[1] *= np.cos(phi)
        jac = basis * scales
        return cls(
            propagate(xyz * u.m, *((q, jac[:, i : i + 1]) for i, q in enumerate(args))),
            ellipsoid,
            frame,
            epoch,
        )

    def _inverse(self, phi, lam, h, scales):
        jac = _basis(phi, lam).T
        rho = np.hypot(*self.xyz.nominal.magnitude[:2])
        if rho == 0:
            if any(matrix[:2].nnz for matrix in self.xyz.responses.values()):
                raise ValueError("Angular uncertainty is singular at a pole")
            jac[:2] = 0
        else:
            # Reconstructing this length from cos(latitude) loses precision
            # close to the axis, even for a correctly rounded latitude.
            scales[1] = rho
        jac /= scales[:, None]
        return tuple(
            propagate(value * unit, (self.xyz, jac[i : i + 1]))
            for i, (value, unit) in enumerate(((phi, u.rad), (lam, u.rad), (h, u.m)))
        )

    @property
    def spherical(self):
        """Return geocentric angles in radians and radius in metres."""
        x, y, z = self.xyz.nominal.magnitude
        rho = np.hypot(x, y)
        radius = np.hypot(rho, z)
        return Spherical(
            *self._inverse(
                np.arctan2(z, rho),
                np.arctan2(y, x) if rho else 0.0,
                radius,
                np.array([radius, radius, 1]),
            )
        )

    @property
    def geodetic(self):
        """Return geodetic angles in radians and ellipsoidal height in metres.

        Raise ValueError outside the regular normal-coordinate domain or if
        the inverse does not reproduce the Cartesian point to round-off.
        """
        ell = self.ellipsoid
        xyz = self.xyz.nominal.magnitude
        a, f = ell._radius, ell.flattening
        _, phi, h = erfa.gc2gde(a, f, xyz)
        lam = np.arctan2(xyz[1], xyz[0]) if xyz[:2].any() else 0.0
        tol = 16 * np.finfo(float).eps * max(a, np.max(np.abs(xyz)))

        def reproduces(lam, phi, h):
            return (
                abs(phi) <= np.pi / 2
                and np.max(np.abs(xyz - erfa.gd2gce(a, f, lam, phi, h))) <= tol
            )

        if not reproduces(lam, phi, h):
            lam, phi, h = _normal_coordinates(ell, xyz)
            if not reproduces(lam, phi, h):
                raise ValueError("Geodetic inverse failed to converge")
        if h <= -a * (1 - f) ** 2:
            raise ValueError("Position outside the regular geodetic domain")
        return Geodetic(*self._inverse(phi, lam, h, _scales(ell, phi, h)))

    def offset_normal(self, distance):
        """Return a new position displaced along the outward ellipsoid normal.

        Parameters
        ----------
        distance : Quantity or pint.Quantity
            Signed scalar length, positive upwards. A zero nominal offset
            still transmits uncertainty in the supplied distance.

        Returns
        -------
        Position
            Point in the same frame and epoch. The derivative of the
            displacement along north and east equals the offset divided
            by the respective radii of curvature at the origin.

        Raises
        ------
        TypeError, ValueError
            For an invalid distance, undefined geodetic coordinates or
            a target outside the regular geodetic domain.
        """
        distance = _measurement(distance, u.m)
        step = float(distance.nominal.magnitude)
        if step == 0 and not distance.responses:
            return self
        lat, lon, h = (float(q.nominal.magnitude) for q in self.geodetic)
        ell = self.ellipsoid
        if h + step <= -ell._radius * (1 - ell.flattening) ** 2:
            raise ValueError("Target outside the regular geodetic domain")
        axes = _basis(lat, lon)
        tangent = axes[:, :2]
        radii = _scales(ell, lat, h)[:2]
        derivative = (tangent * (step / radii)) @ tangent.T
        change = propagate(
            (step * axes[:, 2]) * u.m,
            (distance, axes[:, 2:]),
            (self.xyz, derivative),
        )
        return Position(self.xyz + change, ell, self.frame, self.epoch)
