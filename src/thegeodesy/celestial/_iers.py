"""Greenwich angles for IERS solid Earth tides and tidal loading."""

import erfa
import numpy as np

from thegeodesy.referencing import Epoch


def _elements(t):
    """Return s, h, p, N', ps in radians, TN 36 (5.43) and (6.8)."""
    node = erfa.faom03(t)
    moon = erfa.faf03(t) + node
    sun = moon - erfa.fad03(t)
    return moon, sun, moon - erfa.fal03(t), -node, sun - erfa.falp03(t)


def _doodson(tt, rotation):
    """Solid Earth arguments in radians using two-part UT1 and TT."""
    t = ((tt.jd1 - erfa.DJ00) + tt.jd2) / erfa.DJC
    gmst = erfa.gmst06(rotation.jd1, rotation.jd2, tt.jd1, tt.jd2)
    elements = _elements(t)
    return np.stack((gmst + np.pi - elements[0], *elements), axis=-1)


def _utc_day_fraction(epochs):
    """UTC clock seconds from midnight in units of 86400 seconds."""
    if not isinstance(epochs, Epoch) or not epochs.jd1.size:
        raise ValueError("Supply non-empty Epoch values")
    utc = epochs.to_scale("utc")
    if np.any((utc.jd1 < 2441318) | (utc.jd1 >= 2469808)):
        raise ValueError("Expected UTC epochs in [1972, 2050)")

    # TDFRPH (IERS v1.3.0) uses UTC clock seconds / 86400. A UTC
    # quasi-JD fraction stretches a leap day over one whole date unit.
    midnight = Epoch(utc.jd1, -0.5, scale="utc")
    seconds = (utc - midnight).seconds
    if np.any(seconds >= erfa.DAYSEC):
        raise ValueError("UTC leap-second labels are outside the loading model")
    return seconds / erfa.DAYSEC


def _loading_arguments(epochs):
    """Ocean loading angles in radians and interpolation rates in cycles/day."""
    fraction = _utc_day_fraction(epochs)
    tt = epochs.to_scale("tt")
    t = ((tt.jd1 - erfa.DJ00) + tt.jd2) / erfa.DJC
    tau = 2 * np.pi * fraction - erfa.fad03(t)
    angles = np.stack((tau, *_elements(t)), axis=-1)

    # Apply the same Delaunay-to-Doodson transformation to the
    # conventional TDFRPH mean rates for the admittance abscissae.
    anomaly = 0.0362916471 + 1.3e-9 * t
    elongation = 0.0338631920 - 3e-10 * t
    node = -0.0001470938 + 3e-10 * t
    moon = (0.0367481951 - 5e-10 * t) + node
    sun = moon - elongation
    rates = np.stack(
        (1 - elongation, moon, sun, moon - anomaly, -node, sun - 0.0027377786),
        axis=-1,
    )
    return angles, rates
