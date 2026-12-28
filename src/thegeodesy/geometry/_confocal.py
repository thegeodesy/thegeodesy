"""Geometry of oblate spheroids sharing a focal circle."""

from typing import NamedTuple

import numpy as np

from thegeodesy.metrology import Quantity, u


class Confocal(NamedTuple):
    """Reduced latitude and east longitude (rad), positive polar axis (m)."""

    latitude: Quantity
    longitude: Quantity
    axis: Quantity


class ConfocalMetric(NamedTuple):
    """Nominal unit directions and lengths per unit coordinate increment.

    Rows of directions are the Cartesian components along increasing
    reduced latitude, longitude and polar axis, in that order. This
    basis is left-handed. The corresponding scales are in m/rad,
    m/rad and metres per metre respectively.
    """

    directions: np.ndarray
    latitude_scale: u.Quantity
    longitude_scale: u.Quantity
    axis_scale: float


def _axis_squared(rho, z, focal_squared):
    """Positive root in v², retaining complex-step height derivatives."""
    focal = np.sqrt(focal_squared)
    # Near the rim, subtraction of two rounded squares can destroy
    # the entire clearance of an equatorial point above the disc.
    d = np.where(
        abs(rho.real - focal) < focal / 4,
        (rho - focal) * (rho + focal) + z * z,
        rho * rho + z * z - focal_squared,
    )
    if np.any((d.real <= 0) & (z.real == 0)):
        raise ValueError("Confocal coordinates are singular on the focal disc")
    root = np.sqrt(d * d + 4 * focal_squared * z * z)
    if np.any(d.real < 0):
        # Rationalise the smaller difference inside the focal radius.
        return np.where(
            d.real < 0,
            2 * focal_squared * z * z / np.where(d.real < 0, root - d, 1),
            (d + root) / 2,
        )
    return (d + root) / 2


def _frame(sin_beta, cos_beta, lon, axis, focal):
    """Differentiate the meridian ellipse and normalise its tangents."""
    k = np.hypot(axis, focal)
    h = np.hypot(axis, focal * sin_beta)
    x, y = np.cos(lon), np.sin(lon)
    s, c = k * sin_beta / h, axis * cos_beta / h
    directions = np.array([[-s * x, -s * y, c], [-y, x, 0], [c * x, c * y, s]])
    return directions, np.array([h, k * cos_beta, h / k])
