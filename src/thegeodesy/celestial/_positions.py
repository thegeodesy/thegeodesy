"""Simultaneous positions from analytical ERFA ephemerides."""

from collections.abc import Sequence
from dataclasses import dataclass

import erfa
import numpy as np
import pint

from thegeodesy import u
from thegeodesy.referencing import EarthOrientation, Epoch, celestial_to_terrestrial

_PLANETS = {
    "mercury": 1,
    "venus": 2,
    "mars": 4,
    "jupiter": 5,
    "saturn": 6,
    "uranus": 7,
    "neptune": 8,
}


@dataclass(frozen=True, slots=True, eq=False)
class BodyPositions:
    """Geometric vectors and the inputs used to compute them.

    Attributes
    ----------
    epochs : Epoch
        Original instants and input time scale.
    vectors : dict of str to pint.Quantity
        Earth-centre to body vectors in metres, keyed by lower-case name.
    axes : str
        GCRS-aligned or ITRS axes.
    time_scales : dict of str to str
        Ephemeris argument scale for each body.
    ut1, pole : EarthOrientation or None
        Original grids with source metadata and digests for ITRS only.
    ephemeris, centre, convention : str
        Model provider, origin and geometric convention.
    """

    epochs: Epoch
    vectors: dict[str, pint.Quantity]
    axes: str
    time_scales: dict[str, str]
    ut1: EarthOrientation | None
    pole: EarthOrientation | None
    ephemeris: str = "erfa"
    centre: str = "Earth"
    convention: str = "simultaneous geometric"


def _names(bodies):
    if isinstance(bodies, str):
        bodies = (bodies,)
    if not isinstance(bodies, Sequence) or not bodies:
        raise ValueError("Expected a non-empty sequence of body names")
    names = []
    for body in bodies:
        if not isinstance(body, str) or body.lower() not in (*_PLANETS, "moon", "sun"):
            raise ValueError(f"Unsupported body {body!r}")
        if body.lower() in names:
            raise ValueError(f"Duplicate body {body!r}")
        names.append(body.lower())
    return names


def _inertial(tt, names):
    """Yield geocentric vectors in astronomical units in request order."""
    if any(name != "moon" for name in names):
        # Both topocentric distances vanish, removing dependence on UT1.
        delta = erfa.dtdb(tt.jd1, tt.jd2, 0, 0, 0, 0)
        tdb = erfa.tttdb(tt.jd1, tt.jd2, delta)
        earth = erfa.epv00(*tdb)[0]["p"]
        bias = erfa.bp00(erfa.DJ00, 0)[0]

    for name in names:
        if name == "moon":
            yield erfa.moon98(tt.jd1, tt.jd2)["p"]
        elif name == "sun":
            yield -earth
        else:
            planet = erfa.plan94(*tdb, _PLANETS[name])["p"]
            yield erfa.rxp(bias.T, planet) - earth


def body_positions(
    epochs: Epoch,
    bodies: str | Sequence[str],
    *,
    ephemeris: str,
    frame: str = "inertial",
    ut1: EarthOrientation | None = None,
    pole: EarthOrientation | None = None,
) -> BodyPositions:
    r"""Compute simultaneous geometric positions relative to the Earth's centre.

    Parameters
    ----------
    epochs : Epoch
        Non-empty instants from 1950-01-01 inclusive to 2050-01-01
        exclusive in TT, within the comparison interval for eraDtdb [1]_.
    bodies : str or sequence of str
        Distinct names, ignoring case. Choose from Moon, Sun, Mercury,
        Venus, Mars, Jupiter, Saturn, Uranus and Neptune.
    ephemeris : {'erfa'}
        Explicit offline analytical model.
    frame : {'inertial', 'terrestrial'}, optional
        GCRS-aligned axes by default, or ITRS via
        :func:`thegeodesy.referencing.celestial_to_terrestrial`.
    ut1, pole : EarthOrientation, optional
        Required only for ITRS. Both grids must cover all UTC instants.

    Returns
    -------
    BodyPositions
        Named Cartesian (x, y, z) vectors in metres, each of shape
        ``epochs.shape + (3,)``, with model and orientation inputs.

    Raises
    ------
    ValueError
        For invalid epochs, names, model, frame or orientation data.

    Notes
    -----
    Moon98 gives the geocentric Moon directly at TT. For the other
    bodies approximate TDB from TT at the geocentre using eraDtdb and
    eraTttdb. Subtract the heliocentric Earth vector :math:`e` from
    EPV00 in BCRS axes, treating these as parallel to GCRS. The Sun
    is at :math:`-e`. For a PLAN94 heliocentric vector :math:`p` in
    mean J2000 equatorial axes use :math:`B^T p-e`, since the frame
    bias :math:`B` maps GCRS to mean J2000 [1]_.

    This Euclidean approximation omits relativistic coordinate corrections,
    light travel time and aberration. Model errors vary by body and date.
    Moon98 has kilometre-scale errors. PLAN94 approximates planetary
    positions with errors reaching hundreds of thousands of kilometres
    for the outer planets [1]_. Use a numerical ephemeris for applications
    requiring higher accuracy.

    References
    ----------
    .. [1] NumFOCUS Foundation (2023). ERFA 2.0.1, eraMoon98 notes 3-5,
       eraDtdb notes 1, 6-7, eraEpv00 returned vectors, eraPlan94 notes
       3-6 and eraBp00 note 2. https://github.com/liberfa/erfa/tree/v2.0.1/src

    Examples
    --------
    >>> from thegeodesy.celestial import body_positions
    >>> from thegeodesy.referencing import Epoch
    >>> t = Epoch.from_mjd(60000, scale="tt")
    >>> result = body_positions(t, ["Moon", "Sun"], ephemeris="erfa")
    >>> result.vectors["moon"].to("km").shape
    (3,)
    """
    if not isinstance(ephemeris, str) or ephemeris != "erfa":
        raise ValueError("Expected ephemeris='erfa'")
    if not isinstance(frame, str) or frame not in ("inertial", "terrestrial"):
        raise ValueError("Expected inertial or terrestrial frame")
    if frame == "inertial" and (ut1 is not None or pole is not None):
        raise ValueError("Orientation grids apply only to terrestrial axes")
    names = _names(bodies)
    if not isinstance(epochs, Epoch) or not epochs.jd1.size:
        raise ValueError("Expected non-empty epochs")
    tt = epochs.to_scale("tt")
    # Epoch normalises jd2 to [-0.5, 0.5), so jd1 identifies the civil day.
    if np.any((tt.jd1 < 2433283) | (tt.jd1 >= 2469808)):
        raise ValueError("Expected TT epochs in [1950, 2050)")

    matrix = None
    if frame == "terrestrial":
        matrix = celestial_to_terrestrial(epochs, ut1=ut1, pole=pole)

    vectors = {}
    for name, vector in zip(names, _inertial(tt, names), strict=True):
        if matrix is not None:
            vector = erfa.rxp(matrix, vector)
        vectors[name] = u.Quantity(vector * erfa.DAU, u.m)

    scales = {name: "tt" if name == "moon" else "tdb" for name in names}
    axes = "ITRS" if matrix is not None else "GCRS-aligned"
    return BodyPositions(epochs, vectors, axes, scales, ut1, pole)
