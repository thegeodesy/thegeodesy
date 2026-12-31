"""Explicit comparison of gravity magnitudes at labelled geometric points."""

from typing import NamedTuple

import numpy as np

from thegeodesy.geometry._confocal import _axis_squared
from thegeodesy.metrology import u

from ._level import LevelEllipsoid
from ._normal import _ACCEL, _latitude, _values, normal_field
from ._sampling import HarmonicEvaluation


class GravityComparison(NamedTuple):
    """Direct difference of gravity magnitudes, in m/s², with both points.

    Coordinates are triples of geocentric latitude, east longitude and
    radius in radians, radians and metres respectively. The caller asserts
    a common body-fixed frame; this result does not transform frames.
    """

    reference: LevelEllipsoid
    observation: tuple[u.Quantity, u.Quantity, u.Quantity]
    comparison_point: tuple[u.Quantity, u.Quantity, u.Quantity]
    gravity: u.Quantity
    normal_gravity: u.Quantity

    @property
    def difference(self):
        """Gravity magnitude minus reference magnitude at the supplied point."""
        return self.gravity - self.normal_gravity


def _compare_gravity(reference, evaluation, reference_point):
    if not isinstance(evaluation, HarmonicEvaluation):
        raise TypeError("Expected a HarmonicEvaluation")
    magnitude = evaluation.field.magnitude
    if magnitude is None:
        raise ValueError("Comparison requires a gravity vector")
    # Comparing gravitational-only acceleration with rotating normal gravity
    # would silently mix conventions. Require a common angular rate.
    rate = 0.0 if evaluation.omega is None else evaluation.omega.m_as(u.rad / u.s)
    # Allow only rounding in conversion of equivalent angular units.
    if not np.isclose(
        rate, reference.omega.m_as(u.rad / u.s), rtol=4 * np.finfo(float).eps, atol=0
    ):
        raise ValueError("Gravity and normal field must use the same rotation rate")
    observation = (evaluation.latitude, evaluation.longitude, evaluation.radius)
    point = observation if reference_point is None else reference_point
    if not isinstance(point, (tuple, list)) or len(point) != 3:
        raise ValueError("Supply reference latitude, longitude and radius")
    phi, lon, r = _latitude(point[0]), _values(point[1], u.rad), _values(point[2], u.m)
    shape = evaluation.radius.shape
    if any(v.ndim and v.shape != shape for v in (phi, lon, r)):
        raise ValueError(
            "Supply reference coordinates matching the observation shape or scalars"
        )
    if np.any(r <= 0):
        raise ValueError("Expected positive reference radii")
    phi, lon, r = (np.broadcast_to(v, shape) for v in (phi, lon, r))
    rho = r * np.where(abs(phi) == np.pi / 2, 0.0, np.cos(phi))
    z = r * np.sin(phi)
    focal = reference.surface.linear_eccentricity.m_as(u.m)
    axis = np.sqrt(_axis_squared(rho, z, focal * focal))
    if np.any(axis <= 0) or not np.isfinite(axis).all():
        raise ValueError("Cannot resolve a positive confocal axis")
    beta = np.arctan2(z / axis, rho / np.hypot(axis, focal))
    normal = normal_field(beta * u.rad, axis * u.m, field=reference)
    gravity = magnitude.to(_ACCEL)
    return GravityComparison(
        reference,
        observation,
        (phi * u.rad, lon * u.rad, r * u.m),
        gravity,
        normal.gravity,
    )
