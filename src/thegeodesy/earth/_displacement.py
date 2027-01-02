"""Conventional solid Earth tide displacement of terrestrial stations."""

from dataclasses import dataclass
from typing import ClassVar, NamedTuple

import numpy as np

from thegeodesy import u
from thegeodesy.celestial import body_positions
from thegeodesy.celestial._iers import _doodson
from thegeodesy.conventions import _tn36
from thegeodesy.conventions import tide_system as _tide_system
from thegeodesy.gravity import spherical_frame
from thegeodesy.gravity._normal import _values
from thegeodesy.referencing import EarthOrientation, Epoch, RotationTime

from ._tides import love_shida

_DIURNAL = np.asarray(_tn36.DIURNAL)
_LONG_PERIOD = np.asarray(_tn36.LONG_PERIOD)


@dataclass(frozen=True, slots=True, eq=False)
class SolidEarthDisplacement:
    """Signed ITRS contributions from IERS (2010), TN 36, section 7.1.1.

    Attributes
    ----------
    edition : str
        Published convention and displacement tables.
    degree2, degree3 : pint.Quantity
        In-phase terms with degree-two latitude corrections, Eqs. 7.5-6.
    latitude : pint.Quantity
        Additional transverse terms in l^(1), Eqs. 7.8-9.
    out_of_phase_diurnal, out_of_phase_semidiurnal : pint.Quantity
        Imaginary Love and Shida contributions, Eqs. 7.10-11.
    diurnal, long_period : pint.Quantity
        Frequency corrections, Eqs. 7.12-13 and printed Tables 7.3a,b.
    station, sun, moon : pint.Quantity
        Original geocentric positions in metres. All vectors have XYZ
        on the last axis. The station is conventional tide-free.
    epochs : Epoch
        Original instants, including the input time scale.
    rotation : RotationTime
        UT1 dates and TT minus UT1 in seconds.
    ephemeris : str
        'supplied' or 'erfa'.
    ut1, pole : EarthOrientation or None
        Source grids if used, including their provenance.
    """

    edition: ClassVar[str] = "IERS Conventions (2010), TN 36, Tables 7.3a,b"
    degree2: u.Quantity
    degree3: u.Quantity
    latitude: u.Quantity
    out_of_phase_diurnal: u.Quantity
    out_of_phase_semidiurnal: u.Quantity
    diurnal: u.Quantity
    long_period: u.Quantity
    station: u.Quantity
    sun: u.Quantity
    moon: u.Quantity
    epochs: Epoch
    rotation: RotationTime
    ephemeris: str
    ut1: EarthOrientation | None
    pole: EarthOrientation | None

    @property
    def total(self):
        """XYZ metres to add once to the tide-free position, including permanent tide."""
        return (
            self.degree2
            + self.degree3
            + self.latitude
            + self.out_of_phase_diurnal
            + self.out_of_phase_semidiurnal
            + self.diurnal
            + self.long_period
        )


class _Site(NamedTuple):
    phi: np.ndarray
    longitude: np.ndarray
    radial: np.ndarray
    north: np.ndarray
    east: np.ndarray

    def xyz(self, r, n, e):
        return (
            r[..., None] * self.radial
            + n[..., None] * self.north
            + e[..., None] * self.east
        )


def _site(xyz):
    x, y, z = np.moveaxis(xyz, -1, 0)
    horizontal = np.hypot(x, y)
    if np.any(horizontal == 0):
        raise ValueError("Station longitude is undefined at the poles")
    phi = np.arctan2(z, horizontal)
    longitude = np.arctan2(y, x)
    axes = spherical_frame(phi * u.rad, longitude * u.rad)
    return _Site(phi, longitude, *np.moveaxis(axes, -2, 0))


def _instantaneous(site, sun, moon):
    """Step 1. Project the body directions onto the station meridian."""
    h2, l2 = love_shida(site.phi * u.rad)
    s, c = np.sin(site.phi), np.cos(site.phi)
    cos2, sin2 = c * c - s * s, 2 * s * c
    cl, sl = np.cos(site.longitude), np.sin(site.longitude)
    degree2 = degree3 = 0
    d_cos = d_sin = q_cos = q_sin = 0

    for vector, ratio in ((sun, _tn36.SUN_EARTH), (moon, _tn36.MOON_EARTH)):
        distance = np.linalg.norm(vector, axis=-1)
        radius_ratio = _tn36.RADIUS / distance
        scale = ratio * _tn36.RADIUS * radius_ratio**3
        direction = vector / distance[..., None]

        # P_n(t) in the radial direction and P'_n(t) times the
        # projection of the body direction onto the tangent plane.
        t = np.sum(direction * site.radial, axis=-1)
        tangent = direction - t[..., None] * site.radial
        degree2 += scale[..., None] * (
            (h2 * (3 * t * t - 1) / 2)[..., None] * site.radial
            + (3 * l2 * t)[..., None] * tangent
        )
        degree3 += (scale * radius_ratio)[..., None] * (
            (0.292 * t * (5 * t * t - 3) / 2)[..., None] * site.radial
            + (0.015 * (15 * t * t - 3) / 2)[..., None] * tangent
        )

        # Eq. 7.7 in axes rotated by station longitude. The sine
        # convention is station minus body longitude, positive east.
        x, y, z = np.moveaxis(direction, -1, 0)
        a, b = cl * x + sl * y, sl * x - cl * y
        d_cos += 3 * scale * z * a
        d_sin += 3 * scale * z * b
        q_cos += 3 * scale * (a * a - b * b)
        q_sin += 6 * scale * a * b

    # Eqs. 7.8-9. The semidiurnal factor includes 1/2.
    latitude = site.xyz(
        np.zeros_like(d_cos),
        -0.0012 * s * s * d_cos - (0.0024 / 2) * s * c * q_cos,
        0.0012 * s * cos2 * d_sin - (0.0024 / 2) * s * s * c * q_sin,
    )

    # Eqs. 7.10-11, in terms of the same scaled P21 and P22.
    h_diurnal, h_semi, l_imag = -0.0025, -0.0022, -0.0007
    diurnal = site.xyz(
        -h_diurnal / 2 * sin2 * d_sin,
        -l_imag * cos2 * d_sin,
        -l_imag * s * d_cos,
    )
    semidiurnal = site.xyz(
        -h_semi / 4 * c * c * q_sin,
        l_imag / 4 * sin2 * q_sin,
        -l_imag / 2 * c * q_cos,
    )
    return degree2, degree3, latitude, diurnal, semidiurnal


def _frequency(site, arguments, diurnal, long_period):
    """Step 2. Sum the in-phase and quadrature amplitudes in mm."""
    s = np.sin(site.phi)
    sin2, cos2 = np.sin(2 * site.phi), np.cos(2 * site.phi)

    # Eq. 7.12. The east component uses the derivative in longitude.
    phase = arguments @ diurnal[:, :6].T + site.longitude[..., None]
    sine, cosine = np.sin(phase), np.cos(phase)
    ri, ro, ti, to = diurnal[:, 6:].T
    daily = site.xyz(
        sin2 * (sine @ ri + cosine @ ro),
        cos2 * (sine @ ti + cosine @ to),
        s * (cosine @ ti - sine @ to),
    )

    # Eq. 7.13. Zonal terms have no east component.
    phase = arguments @ long_period[:, :6].T
    sine, cosine = np.sin(phase), np.cos(phase)
    ri, ro, ti, to = long_period[:, 6:].T
    zonal = site.xyz(
        ((3 * s * s - 1) / 2) * (cosine @ ri + sine @ ro),
        sin2 * (cosine @ ti + sine @ to),
        np.zeros_like(s),
    )
    return daily * 1e-3, zonal * 1e-3


def _position(value, name, low, high):
    with np.errstate(over="raise", invalid="raise"):
        xyz = _values(value, u.m)
    if xyz.shape[-1:] != (3,) or not xyz.size:
        raise ValueError(f"Expected non-empty {name} XYZ triples")
    radius = np.hypot.reduce(xyz, axis=-1)
    if np.any((radius < low) | (radius > high)):
        raise ValueError(f"Expected {name} distance in [{low:g}, {high:g}] m")
    return xyz


def _times(epochs, ut1):
    if not isinstance(epochs, Epoch) or not epochs.jd1.size:
        raise ValueError("Supply non-empty Epoch values")
    tt = epochs.to_scale("tt")
    if np.any((tt.jd1 < 2433283) | (tt.jd1 >= 2469808)):
        raise ValueError("Expected TT epochs in [1950, 2050)")
    if isinstance(ut1, EarthOrientation):
        if ut1.component != "ut1":
            raise ValueError("Select the UT1 grid using UT1 quality flags")
        rotation = ut1.rotation(epochs.to_scale("utc"))
    elif isinstance(ut1, RotationTime):
        rotation = ut1
    else:
        raise TypeError("Supply UT1 as EarthOrientation or RotationTime")
    if rotation.jd1.shape != epochs.shape:
        raise ValueError("Supply one UT1 date per epoch")
    offset = ((tt.jd1 - rotation.jd1) + (tt.jd2 - rotation.jd2)) * 86400
    # Apply the domain limit to the supplied seconds. Even a two-part
    # date subtraction can round an endpoint slightly outwards.
    delta = rotation.tt_minus_ut1
    if np.any((delta < -300) | (delta > 300)) or np.any(abs(offset - delta) > 1e-9):
        raise ValueError("UT1 dates and TT minus UT1 must agree with epochs")
    return tt, rotation


def iers2010_displacement(
    station: u.Quantity,
    epochs: Epoch,
    *,
    ut1: RotationTime | EarthOrientation,
    frame: str,
    tide_system: str,
    already_applied: bool,
    sun: u.Quantity | None = None,
    moon: u.Quantity | None = None,
    ephemeris: str | None = None,
    pole: EarthOrientation | None = None,
) -> SolidEarthDisplacement:
    r"""Compute the solid Earth tide to add to a tide-free station position.

    Parameters
    ----------
    station : pint.Quantity
        Geocentric ITRS XYZ lengths of shape (..., 3) at the requested
        instants. The leading axes must broadcast with the epoch shape.
        Supply radii from 6300 to 6500 km, excluding the exact poles.
    epochs : Epoch
        Non-empty instants in [1950, 2050) TT. UTC and TAI are converted
        to TT. Check the active leap-second table for UTC conversions.
    ut1 : RotationTime or EarthOrientation
        Matching two-part UT1 dates with TT minus UT1 (within 300 s,
        consistent to 1 ns), or a local UT1 grid covering the epochs.
    frame : {'ITRS'}
        Common terrestrial axes of all supplied vectors.
    tide_system : {'tide-free'}
        Permanent tide convention of the station.
    already_applied : bool
        Confirm with False that the solid Earth tide has not been applied.
    sun, moon : pint.Quantity, optional
        Simultaneous geometric geocentric ITRS XYZ lengths of shape
        ``epochs.shape + (3,)``. Supply both or neither. Distance checks
        allow 140-160 million km for the Sun and 340000-420000 km for
        the Moon. They cannot establish frame or epoch agreement.
    ephemeris : {'erfa'}, optional
        Select the offline analytical model instead of supplying vectors.
        Requires UT1 and polar motion grids. See
        :func:`thegeodesy.celestial.body_positions` for accuracy limits.
        Daily orientation omits subdaily terms and observed celestial
        pole offsets.
    pole : EarthOrientation, optional
        Local polar motion grid, required only with the analytical model.

    Returns
    -------
    SolidEarthDisplacement
        Signed terms and their ``total`` in ITRS metres with broadcast
        leading axes and XYZ last. Add the total once to ``station``.

    Raises
    ------
    TypeError, ValueError
        For invalid conventions, missing or conflicting inputs, incompatible
        shapes, non-finite or masked values, or insufficient grid coverage.
    FloatingPointError
        If coordinate conversion overflows.

    Notes
    -----
    This implements the printed TN 36 model [1]_. With unit station and
    body directions :math:`r,b`, set :math:`t=r\cdot b`. The surface
    gradient of :math:`P_n(t)` is :math:`P'_n(t)(b-tr)`. Thus each body
    at distance :math:`d` contributes, for degrees two and three,

    .. math::

        \frac{M_b}{M_E} a (a/d)^{n+1}
        [h_n P_n(t)r + l_n P'_n(t)(b-tr)].

    Use equatorial radius :math:`a` and the mass ratios of Tables 1.1
    and 3.1, rounding Sun/Earth to 332946.0482 as in DEHANTTIDEINEL.
    Both bodies enter both degrees. The latitude and phase corrections
    use geocentric latitude and east longitude. The permanent deformation
    is already present. Do not add Eq. 7.14 again.

    For Step 2 use the eleven diurnal and five zonal lines of printed
    Tables 7.3a,b, with GMST06 at UT1 and TT and Delaunay arguments at
    TT. This differs from the 31 diurnal lines and UTC-hour arguments
    in the later v1.3.0 software [2]_. No loading, pole tide, station
    motion or tide-system conversion is performed.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, Chapters 5-6 and section 7.1.1,
       Eqs. 7.5-13, pp. 103-108. https://iers-conventions.obspm.fr/conventions_versions.php
    .. [2] IERS Conventions Centre (2018). Working version 1.3.0,
       Chapter 7, DEHANTTIDEINEL and STEP2DIU.
       https://iers-conventions.obspm.fr/chapter7.php

    Examples
    --------
    Use geometric vectors and a synthetic 64 s TT minus UT1 at J2000.

    >>> from thegeodesy import u
    >>> from thegeodesy.earth import iers2010_displacement
    >>> from thegeodesy.referencing import Epoch, RotationTime
    >>> tide = iers2010_displacement(
    ...     [6378, 0, 0] * u.km, Epoch(2451545, scale="tt"),
    ...     ut1=RotationTime(2451545, -64 / 86400, 64),
    ...     frame="ITRS", tide_system="tide-free", already_applied=False,
    ...     sun=[150e6, 0, 0] * u.km, moon=[0, 384400, 0] * u.km)
    >>> tide.total.to("mm").magnitude.round(3).tolist()
    [-9.52, -0.339, -0.634]
    """
    if not isinstance(frame, str) or frame != "ITRS":
        raise ValueError("Supply geocentric ITRS vectors")
    if _tide_system(tide_system) != "tide-free" or already_applied is not False:
        raise ValueError("Supply a tide-free station with already_applied=False")

    xyz = _position(station, "station", 6.3e6, 6.5e6)
    site = _site(xyz)
    tt, rotation = _times(epochs, ut1)
    np.broadcast_shapes(xyz.shape[:-1], epochs.shape)

    if ephemeris is None:
        if pole is not None or sun is None or moon is None:
            raise ValueError("Supply Sun and Moon together or select an ephemeris")
    else:
        if sun is not None or moon is not None:
            raise ValueError("Do not mix supplied vectors and an ephemeris")
        if not isinstance(ut1, EarthOrientation):
            raise ValueError("The analytical ephemeris requires a UT1 grid")
        if not isinstance(pole, EarthOrientation) or pole.component != "pole":
            raise ValueError("Select a pole grid using polar motion quality flags")
        bodies = body_positions(
            epochs,
            ["sun", "moon"],
            ephemeris=ephemeris,
            frame="terrestrial",
            ut1=ut1,
            pole=pole,
        )
        sun, moon = bodies.vectors["sun"], bodies.vectors["moon"]

    solar = _position(sun, "Sun", 1.4e11, 1.6e11)
    lunar = _position(moon, "Moon", 3.4e8, 4.2e8)
    if solar.shape != (*epochs.shape, 3) or lunar.shape != solar.shape:
        raise ValueError("Supply one Sun and Moon vector per epoch")

    step1 = _instantaneous(site, solar, lunar)
    step2 = _frequency(site, _doodson(tt, rotation), _DIURNAL, _LONG_PERIOD)
    return SolidEarthDisplacement(
        *(term * u.m for term in (*step1, *step2)),
        station=xyz * u.m,
        sun=solar * u.m,
        moon=lunar * u.m,
        epochs=epochs,
        rotation=rotation,
        ephemeris=ephemeris or "supplied",
        ut1=ut1 if isinstance(ut1, EarthOrientation) else None,
        pole=pole,
    )
