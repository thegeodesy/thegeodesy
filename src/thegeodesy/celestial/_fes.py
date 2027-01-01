"""Equilibrium arguments and nodal modulation for station tides."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_WAVES = frozenset("Q1 O1 P1 K1 N2 M2 S2 K2 MM MF SSA".split())


@dataclass(frozen=True, slots=True, eq=False)
class FESArguments:
    """Greenwich arguments and FES nodal modulation for the requested waves.

    Attributes
    ----------
    waves : tuple of str
        Wave names in column order.
    greenwich : ndarray
        Equilibrium phases G in radians in [0, 2π).
    phase : ndarray
        Signed nodal phase corrections u in radians.
    factor : ndarray
        Dimensionless nodal amplitude multipliers f.

    All arrays have the input epoch shape followed by a wave axis.
    """

    waves: tuple[str, ...]
    greenwich: np.ndarray
    phase: np.ndarray
    factor: np.ndarray

    @property
    def phasors(self):
        """Complex ndarray of f exp(i(G + u)) for lagged station coefficients."""
        return self.factor * np.exp(1j * (self.greenwich + self.phase))


def _date(value):
    if isinstance(value, (list, tuple)):
        return np.stack([_date(item) for item in value])
    if hasattr(value, "units") or hasattr(value, "unit") or hasattr(value, "mask"):
        raise TypeError("Supply unmasked numerical MJD values in days")
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError("Expected real Modified Julian Dates")
    if array.dtype.kind == "f" and array.itemsize < 8:
        raise TypeError("Floating MJD values require at least double precision")
    if not np.all((array >= -21505.5) & (array <= 124594.5)):
        raise ValueError("Dates must be finite and within two centuries of J2000")
    return array.astype(float, copy=False)


def _elements(ut1, tt):
    # ASTRO5 mean elements in degrees per Julian century from J2000 TT.
    t = (tt - 51544.5) / 36525
    moon = 218.3164477 + t * (
        481267.88123421 + t * (-0.0015786 + t * (1.855835e-6 - t * 1.53388e-8))
    )
    elongation = 297.8501921 + t * (
        445267.1114034 + t * (-0.0018819 + t * (1.83195e-6 - t * 8.8445e-9))
    )
    perigee = 83.3532465 + t * (4069.0137287 - t * (0.01032 + t * 1.249172e-5))
    node = 125.04452 + t * (-1934.136261 + t * (0.0020708 + t * 2.22222e-6))

    # Solar rotation, lunar time and the anomalistic month form a basis
    # for the diurnal and semidiurnal families. Retain the sine offsets.
    rotation = 360 * (ut1 % 1)
    lunar_time = rotation - elongation % 360
    solar_perigee = 282.94 + 1.7192 * t
    return lunar_time, moon, perigee, elongation, node, solar_perigee


def _angles(ut1, tt):
    lunar_time, moon, perigee, elongation, node, _ = _elements(ut1, tt)
    rotation = 360 * (ut1 % 1)
    month = (moon - perigee) % 360
    moon = moon % 360
    sun = (moon - elongation % 360) % 360
    o1 = lunar_time - moon - 90
    k1 = rotation + sun + 90
    angles = {
        "O1": o1,
        "Q1": o1 - month,
        "K1": k1,
        "P1": rotation - sun - 90,
        "M2": 2 * lunar_time,
        "N2": 2 * lunar_time - month,
        "S2": 2 * rotation,
        "K2": 2 * (rotation + sun),
        "MM": month,
        "MF": 2 * moon,
        "SSA": 2 * sun,
    }
    return angles, np.deg2rad(node % 360)


def _modulation(node):
    # Schureman's half-angle construction on the complex plane remains
    # continuous through the pole of tan(N/2).
    x, y = np.cos(node / 2), np.sin(node / 2)
    a = x + 1.01883j * y
    b = x + 0.64412j * y
    xi = np.angle(np.exp(1j * node) / (a * b))
    nu = np.angle(a / b)
    cosine = 0.913694997 - 0.035692561 * np.cos(node)
    sine_squared = 1 - cosine**2
    sine = np.sqrt(sine_squared)
    half_cosine_squared = (1 + cosine) / 2

    # The K waves contain both solar and lunar forcing. The historical
    # amplitude and phase constants were rounded separately.
    diurnal = 2 * sine * cosine * np.exp(1j * nu)
    semidiurnal = sine_squared * np.exp(2j * nu)
    k1 = np.sqrt(0.8965 * abs(diurnal) ** 2 + 0.6001 * diurnal.real + 0.1006)
    k2 = np.sqrt(19.0444 * sine_squared**2 + 2.7702 * semidiurnal.real + 0.0981)
    solar = np.ones_like(node), np.zeros_like(node)
    lunar_one = sine * half_cosine_squared / 0.38, 2 * xi - nu
    lunar_two = half_cosine_squared**2 / 0.9154, 2 * (xi - nu)
    return {
        "SSA": solar,
        "S2": solar,
        "P1": solar,
        "MM": ((2 / 3 - sine_squared) / 0.5021, solar[1]),
        "MF": (sine_squared / 0.1578, -2 * xi),
        "Q1": lunar_one,
        "O1": lunar_one,
        "M2": lunar_two,
        "N2": lunar_two,
        "K1": (k1, -np.angle(diurnal + 0.3347)),
        "K2": (k2, -np.angle(semidiurnal + 0.0727)),
    }


def fes_arguments(ut1_mjd, tt_mjd, *, waves):
    """Compute Greenwich arguments and FES modulation for supplied waves.

    Parameters
    ----------
    ut1_mjd, tt_mjd : array_like
        Modified Julian Dates in days on UT1 and TT respectively for the
        same instants, within two Julian centuries of J2000. Supply matching
        shapes and unmasked dates. Floating inputs must have at least
        double precision. Convert UTC with appropriate
        Earth orientation and leap second data before calling.
    waves : sequence of str
        Non-empty selection of unique uppercase names from Q1, O1, P1,
        K1, N2, M2, S2, K2, MM, MF and SSA.

    Returns
    -------
    FESArguments
        Radian angles and dimensionless factors in input order. A scalar
        date gives one vector. For amplitude A and Greenwich lag L, the
        physical contribution is A f cos(G + u - L).

    Notes
    -----
    UT1 supplies mean solar time. TT supplies the ASTRO5 mean elements
    (Meeus, Astronomical Algorithms, 2nd ed., chapters 22 and 47, with
    the FES polynomial rounding). Nodal factors use Schureman, Manual of
    Harmonic Analysis and Prediction of Tides, Special Publication 98,
    Table 2 and equations 224 and 232. The numerical convention targets
    FES arguments as evaluated by pyTMD 3.1.0. No minor waves are inferred.

    Examples
    --------
    >>> from thegeodesy.celestial import fes_arguments
    >>> args = fes_arguments(60000.125, 60000.1258, waves=["S2"])
    >>> args.phasors.round(12)
    array([0.+1.j])
    """
    if isinstance(waves, str) or not isinstance(waves, Sequence):
        raise TypeError("Supply a sequence of wave names")
    names = tuple(waves)
    if not names or any(not isinstance(w, str) or w not in _WAVES for w in names):
        raise ValueError("Select supported uppercase wave names")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate wave name")
    ut1, tt = _date(ut1_mjd), _date(tt_mjd)
    if ut1.shape != tt.shape:
        raise ValueError("UT1 and TT must have matching shapes")
    angles, node = _angles(ut1, tt)
    modulation = _modulation(node)
    degrees = np.stack([angles[w] for w in names], axis=-1)
    # A negative angle just below zero can round to 360 on reduction.
    reduced = degrees % 360
    factor, phase = zip(*(modulation[w] for w in names), strict=True)
    return FESArguments(
        names,
        np.deg2rad(np.where(reduced == 360, 0, reduced)),
        np.stack(phase, axis=-1),
        np.stack(factor, axis=-1),
    )


def tidal_arguments(ut1_mjd, tt_mjd):
    """Compute the six Greenwich arguments for explicit tidal lines.

    Parameters
    ----------
    ut1_mjd, tt_mjd : array_like
        Modified Julian Dates in days for the same instants on UT1 and TT,
        with matching shapes. Use unmasked double precision dates within
        two Julian centuries of J2000. Resolve UTC and Earth orientation
        before calling.

    Returns
    -------
    ndarray
        Angles in radians with a final axis of length six. The order is
        mean lunar time, mean longitudes of Moon and Sun, lunar perigee,
        **negative** ascending lunar node and solar perigee. Angles are
        equivalent modulo a turn. No constant phase offsets are included.

    Notes
    -----
    Use the ASTRO5 elements of `fes_arguments` and the solar perigee
    approximation 282.94 + 1.7192 T degrees for Julian centuries T from
    J2000 TT. The negative node follows the HW95 convention (Hartmann
    and Wenzel, 1995, doi:10.1029/95GL03324). Multiply these arguments
    by the integer line multipliers before forming complex exponentials.
    Explicit satellites already represent nodal modulation. Avoid a
    second FES modulation. Unwrap angles before estimating rates across
    a wrap, using sufficiently closely spaced samples.

    Examples
    --------
    >>> from thegeodesy.celestial import tidal_arguments
    >>> import numpy as np
    >>> angles = tidal_arguments(51544.4993, 51544.5)
    >>> float(np.rad2deg(angles[4]).round(5))
    -125.04452
    """
    ut1, tt = _date(ut1_mjd), _date(tt_mjd)
    if ut1.shape != tt.shape:
        raise ValueError("UT1 and TT must have matching shapes")
    tau, moon, perigee, elongation, node, solar_perigee = _elements(ut1, tt)
    sun = (moon % 360 - elongation % 360) % 360
    return np.deg2rad(
        np.stack(
            (tau, moon % 360, sun, perigee % 360, -(node % 360), solar_perigee), axis=-1
        )
    )
