"""Exterior harmonics at broadcast coordinates or identified, dated sites."""

from dataclasses import dataclass

import numpy as np

from thegeodesy import u
from thegeodesy.data import ObservationVector
from thegeodesy.fields import (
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
    longitude,
    radius,
    *,
    gm,
    reference_radius,
    omega=None,
    block_size=64,
    quantities=None,
):
    """Evaluate a nominal exterior series on broadcast coordinates.

    Parameters
    ----------
    coefficients : Harmonics
        Fully normalised real coefficients in the body-fixed axes.
    latitude, longitude : pint.Quantity
        Geocentric latitude in [-90, 90] degrees and east longitude in
        angular units. Longitude fixes the meridian at a pole.
    radius : pint.Quantity
        Positive distance from the origin. Equal-length vectors describe
        paired points. Use explicit singleton axes for a product grid.
    gm, reference_radius : pint.Quantity
        Positive scalar gravitational parameter and series radius in
        units compatible with m³/s² and metres.
    omega : pint.Quantity, optional
        Nonnegative scalar angular speed about z. Includes centrifugal
        potential and acceleration when supplied.
    block_size : int, optional
        Maximum sites per synthesis block, default 64.
    quantities : sequence of str, optional
        Select quantities as for `harmonic_field`. Vector projections require
        the vector to be requested.

    Returns
    -------
    HarmonicEvaluation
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
    """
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
