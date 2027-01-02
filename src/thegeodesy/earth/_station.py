"""Conventional tidal displacement at one terrestrial reference marker."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from thegeodesy import u
from thegeodesy.celestial._iers import _utc_day_fraction
from thegeodesy.conventions import _tn36
from thegeodesy.data import OceanPoleGrid
from thegeodesy.gravity._normal import _values
from thegeodesy.referencing import EarthOrientation, Epoch, RotationTime

from ._atmospheric_loading import AtmosphericLoading
from ._displacement import SolidEarthDisplacement, _site, iers2010_displacement
from ._ocean import OceanLoadingDisplacement, _ocean_translation, iers2010_ocean_loading
from ._pole_tide import (
    PoleTideDisplacement,
    _PoleModel,
    iers2010_ocean_pole_tide,
    iers2010_solid_pole_tide,
)


def _sum_metres(first, *others):
    with np.errstate(over="raise", invalid="raise"):
        result = _values(first, u.m).copy()
        for term in others:
            result += _values(term, u.m)
    return result * u.m


@dataclass(frozen=True, slots=True, eq=False)
class StationDisplacement:
    """Five conventional station displacements at the same instants.

    Attributes
    ----------
    solid_earth : SolidEarthDisplacement
        Body tide, including permanent deformation, station and ephemeris.
    ocean_loading : OceanLoadingDisplacement
        Local loading in the origin convention of the supplied harmonics.
    atmospheric_s1, atmospheric_s2 : pint.Quantity
        Diurnal and semidiurnal atmospheric loading in ITRS XYZ metres.
    solid_pole, ocean_pole : PoleTideDisplacement
        Solid Earth and ocean pole tides, with common observed and
        reference pole coordinates and extrapolation flags.
    atmospheric_cm : pint.Quantity
        Effective CM coefficients in metres in up, east, north row order.
        Interpret them with ``atmospheric_time_scale``.
    atmospheric_loading : AtmosphericLoading or None
        Original station sample with grid origin, coordinates and digest.
        None for directly supplied coefficients.
    atmospheric_translation : {'tn36', None}
        Table 7.6 if applied to CE coefficients, otherwise None.
    atmospheric_time_scale : {'ut1', 'utc'}
        Midnight reference for both atmospheric tides.
    ocean_cmc : pint.Quantity or None
        Crust origin coefficients in metres in ``ocean_loading.waves`` order.
        None if the harmonics already include geocentre motion.
    ocean_translation : pint.Quantity or None
        Signed XYZ metres added to crust-fixed loading to refer it to the
        whole Earth's centre of mass (CM). None for CM harmonics.
    """

    solid_earth: SolidEarthDisplacement
    ocean_loading: OceanLoadingDisplacement
    atmospheric_s1: u.Quantity
    atmospheric_s2: u.Quantity
    solid_pole: PoleTideDisplacement
    ocean_pole: PoleTideDisplacement
    atmospheric_cm: u.Quantity
    ocean_cmc: u.Quantity | None
    ocean_translation: u.Quantity | None
    atmospheric_loading: AtmosphericLoading | None = None
    atmospheric_translation: Literal["tn36"] | None = None

    @property
    def atmospheric_time_scale(self) -> Literal["ut1", "utc"]:
        """Time scale of the S1 and S2 harmonic arguments."""
        if self.atmospheric_loading is None:
            return "ut1"
        return self.atmospheric_loading.time_scale

    @property
    def pole_model(self) -> _PoleModel:
        """Reference pole selected for both pole tides."""
        return self.solid_pole.pole_model

    @property
    def ocean_xyz(self) -> u.Quantity:
        """Ocean tidal loading including geocentre motion, in ITRS metres."""
        xyz = self.ocean_loading.xyz(
            self.solid_pole.latitude, self.solid_pole.longitude
        )
        if self.ocean_translation is None:
            return xyz
        return _sum_metres(xyz, self.ocean_translation)

    @property
    def atmospheric_xyz(self) -> u.Quantity:
        """Combined S1 and S2 atmospheric pressure loading in ITRS metres."""
        return _sum_metres(self.atmospheric_s1, self.atmospheric_s2)

    @property
    def total(self) -> u.Quantity:
        """Displacement to add once, in metres with XYZ on the final axis."""
        return _sum_metres(
            self.solid_earth.total,
            self.ocean_xyz,
            self.atmospheric_xyz,
            self.solid_pole.xyz,
            self.ocean_pole.xyz,
        )

    @property
    def displaced_station(self) -> u.Quantity:
        """Station position with all five effects included, in ITRS metres."""
        return _sum_metres(self.total, self.solid_earth.station)


def _atmospheric_coefficients(cm, loading, translation):
    if (cm is None) == (loading is None):
        raise ValueError("Supply exactly one of atmospheric_cm and atmospheric_loading")
    if loading is not None and not isinstance(loading, AtmosphericLoading):
        raise TypeError("Supply an AtmosphericLoading station sample")
    if loading is not None and loading.origin == "CE":
        if not isinstance(translation, str) or translation != "tn36":
            raise ValueError("CE loading requires atmospheric_translation='tn36'")
    elif translation is not None:
        raise ValueError("Omit atmospheric_translation for CM loading")

    values = _values(cm if loading is None else loading.coefficients, u.m)
    if values.shape != (3, 4):
        raise ValueError("Supply (3, 4) CM atmospheric displacement coefficients")
    return values


def _atmospheric_tides(axes, fraction, coefficients):
    """Harmonic synthesis from midnight, TN 36 Eq. 7.19."""
    angle = 2 * np.pi * fraction

    def displacement(phase, a, b):
        local = np.cos(phase)[..., None] * a + np.sin(phase)[..., None] * b
        return local @ axes

    a1, b1, a2, b2 = coefficients.T
    return displacement(angle, a1, b1), displacement(2 * angle, a2, b2)


def iers2010_station_displacement(
    station: u.Quantity,
    epochs: Epoch,
    *,
    ut1: EarthOrientation | RotationTime,
    pole: EarthOrientation | tuple[u.Quantity, u.Quantity],
    frame: str,
    tide_system: str,
    already_applied: bool,
    amplitudes: u.Quantity,
    lags: u.Quantity,
    waves: Sequence[str],
    ocean_geocentre: bool,
    atmospheric_cm: u.Quantity | None = None,
    atmospheric_loading: AtmosphericLoading | None = None,
    atmospheric_translation: Literal["tn36"] | None = None,
    ocean_pole_coefficients: OceanPoleGrid | np.ndarray,
    ocean_cmc: u.Quantity | None = None,
    pole_model: _PoleModel = "mean-2010",
    sun: u.Quantity | None = None,
    moon: u.Quantity | None = None,
    ephemeris: str | None = None,
) -> StationDisplacement:
    r"""Combine the five IERS tidal displacements at one tide-free station.

    Parameters
    ----------
    station : pint.Quantity
        One conventional ITRS position, a length vector of shape (3,)
        in XYZ order. Use a fixed position for the calculation, with
        radius 6300 to 6500 km and defined longitude.
    epochs : Epoch
        Non-empty instants in any order. Use 1972 onwards in UTC, before
        2050 in both UTC and TT. The 2010 pole starts at J1976.0. Ocean
        loading excludes the inserted second of a UTC leap day.
    ut1 : EarthOrientation or RotationTime
        Daily UT1 grid or one consistent two-part UT1 date and TT minus
        UT1 per epoch. See :func:`iers2010_displacement`.
    pole : EarthOrientation or pair of pint.Quantity
        Polar motion grid or absolute angular coordinates (xp, yp) for
        each epoch. Both grids are required for the ERFA ephemeris.
    frame : {'ITRS'}
        Common axes of the station and any supplied body vectors.
    tide_system : {'tide-free'}
        Permanent tide convention of the input position.
    already_applied : bool
        Confirm with False that none of the five displacements is present.
    amplitudes, lags : pint.Quantity
        Ocean loading lengths and Greenwich lag angles of shape (3, 11)
        in BLQ row order, radial, west, south.
    waves : sequence of str
        The eleven column names of :func:`iers2010_ocean_loading`.
    ocean_geocentre : bool
        True for ocean harmonics including geocentre motion. False
        requires the matching ``ocean_cmc`` to translate crust-fixed loading.
    atmospheric_cm : pint.Quantity, optional
        CM atmospheric displacement coefficients of shape (3, 4) in
        length units. Supply radial up, east and north rows, with columns
        S1 cosine, S1 sine, S2 cosine and S2 sine relative to UT1 midnight.
        For the conventional model use the phase-adjusted Ray and Ponte
        (2003) loading coefficients from section 7.1.3 of [1]_.
        Supply exactly one of this argument and ``atmospheric_loading``.
    atmospheric_loading : AtmosphericLoading, optional
        Grid sample for the same marker. Ray and Ponte uses UT1.
        TU Wien uses UTC clock seconds from midnight divided by 86400,
        a separate model [4]_ with S3 excluded.
    atmospheric_translation : {'tn36'}, optional
        Required for Ray and Ponte CE. Add the printed XYZ translation
        of Table 7.6 [1]_ to refer the station to CM. Omit for all CM
        inputs. See the qualification in the notes below.
    ocean_pole_coefficients : OceanPoleGrid or numpy.ndarray
        CM-corrected Desai grid or three complex station coefficients
        in radial, north, east order. The grid requires absolute
        geocentric latitude at most 89.75 degrees.
    ocean_cmc : pint.Quantity, optional
        Ocean geocentre lengths of shape (11, 3, 2) in ``waves`` order,
        then **X, Y, Z**, then cosine and sine. Reorder the Z, X, Y
        pairs in Onsala CMC files [2]_ before use. Omit for CM harmonics.
    pole_model : {'mean-2010', 'secular-2018'}, default 'mean-2010'
        Use the published mean pole or the 2018 working revision [3]_
        for both pole tides. See :func:`iers2010_solid_pole_tide` for
        extrapolation flags and limits.
    sun, moon : pint.Quantity, optional
        Geometric geocentric ITRS positions, one XYZ length vector per
        epoch. Supply both together when omitting ``ephemeris``.
    ephemeris : {'erfa'}, optional
        Resolve the Sun and Moon offline with daily Earth orientation.
        This excludes subdaily orientation and observed celestial pole
        offsets. Omit when supplying vectors.

    Returns
    -------
    StationDisplacement
        Inspect the components or add ``total`` in metres once. The
        ``displaced_station`` already includes the total. Both quantities
        have shape ``epochs.shape + (3,)`` in ITRS XYZ order.

    Raises
    ------
    TypeError, ValueError
        For invalid units, shapes, conventions, history, epochs, coverage
        or conflicting inputs.
    FloatingPointError
        If conversion or displacement arithmetic exceeds numerical range.

    Notes
    -----
    Section 7.1 of [1]_ expresses station motion as the sum of the
    body tide, ocean and atmospheric tidal loading, and solid Earth and
    ocean pole tides. Evaluate all five at the original marker. Rotate
    the local components with its geocentric latitude and east longitude
    before adding the Cartesian vectors in the whole Earth CM frame.

    For crust-fixed ocean loading add the translation of Eqs. 7.17-18,
    :math:`\sum_k (C_k\cos\chi_k + S_k\sin\chi_k)`. Use the eleven
    principal arguments of the HARDISP calculation including the
    quarter-turn offsets. Only the local loading uses all 342 lines.
    With :math:`T` in UT1 days from midnight, Eq. 7.19 gives the
    atmospheric terms for :math:`j=1,2` as

    .. math::

       \mathbf d_j = \mathbf A_j \cos(2\pi jT)
                   + \mathbf B_j \sin(2\pi jT).

    For CE loading, project the translation coefficients in Eq. 7.20
    onto the station axes and add them once, inverting Eq. 7.18.
    This explicitly selected combination of the Bern archive CE grid
    and Table 7.6 is a conventional calculation. Its radial amplitudes
    differ from Fig. 7.1 of [1]_. Equivalence to the original CM grid
    is unverified. No additional phase shift is applied.

    Check the origin and phase reference of any direct coefficients.
    Apply no further atmospheric geocentre shift or ocean response to
    pressure. Non-tidal loading, tectonic motion and instrument offsets
    are separate.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, sections 7.1.1-5, pp. 99-118.
       https://iers-conventions.obspm.fr/conventions_versions.php
    .. [2] Scherneck, H.-G. (2011). Correction for the motion of the
       centre of mass of the solid Earth, Onsala Space Observatory.
       https://barre.oso.chalmers.se/loading/cmc.html
    .. [3] IERS Conventions Centre (1 February 2018). Working Chapter 7,
       sections 7.1.4-5. https://iers-conventions.obspm.fr/chapter7.php
    .. [4] TU Wien, VMF Data Server. Atmospheric Pressure Loading.
       https://vmf.geo.tuwien.ac.at/products.html

    Examples
    --------
    Use synthetic body positions, Earth orientation and loading inputs.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import iers2010_station_displacement
    >>> from thegeodesy.referencing import Epoch, RotationTime
    >>> result = iers2010_station_displacement(
    ...     [6378, 0, 0] * u.km, Epoch(2451545, scale="tt"),
    ...     ut1=RotationTime(2451545, -64 / 86400, 64),
    ...     pole=(0.12 * u.arcsec, 0.35 * u.arcsec),
    ...     frame="ITRS", tide_system="tide-free", already_applied=False,
    ...     amplitudes=np.full((3, 11), 0.1) * u.mm,
    ...     lags=np.zeros((3, 11)) * u.deg, ocean_geocentre=True,
    ...     waves="M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa".split(),
    ...     atmospheric_cm=np.eye(3, 4) * u.mm,
    ...     ocean_pole_coefficients=np.array([0.1j, 0.02, 0.03j]),
    ...     sun=[150e6, 0, 0] * u.km, moon=[0, 384400, 0] * u.km)
    >>> result.total.to("mm").magnitude.round(3).tolist()
    [-10.787, -0.077, 0.072]
    """
    if type(ocean_geocentre) is not bool:
        raise ValueError("Declare ocean_geocentre as True or False")
    if ocean_geocentre and ocean_cmc is not None:
        raise ValueError("Omit ocean_cmc when the harmonics include geocentre motion")
    if not ocean_geocentre and ocean_cmc is None:
        raise ValueError("Supply ocean_cmc for crust-fixed ocean loading")
    if np.shape(station) != (3,):
        raise ValueError("Supply one fixed station XYZ vector")

    with np.errstate(over="raise", invalid="raise", under="raise"):
        air = _atmospheric_coefficients(
            atmospheric_cm, atmospheric_loading, atmospheric_translation
        )
        cmc = None if ocean_cmc is None else _values(ocean_cmc, u.m)
        if cmc is not None and cmc.shape != (11, 3, 2):
            raise ValueError(
                "Supply (11, 3, 2) ocean_cmc in wave, XYZ, cosine/sine order"
            )

    body = iers2010_displacement(
        station,
        epochs,
        ut1=ut1,
        frame=frame,
        tide_system=tide_system,
        already_applied=already_applied,
        sun=sun,
        moon=moon,
        ephemeris=ephemeris,
        pole=pole if ephemeris is not None else None,
    )
    site = _site(body.station.m_as(u.m))
    latitude, longitude = site.phi * u.rad, site.longitude * u.rad
    solid_pole = iers2010_solid_pole_tide(
        latitude,
        longitude,
        epochs,
        pole=pole,
        pole_model=pole_model,
        already_applied=already_applied,
    )
    ocean_pole = iers2010_ocean_pole_tide(
        latitude,
        longitude,
        epochs,
        pole=pole,
        pole_model=pole_model,
        already_applied=already_applied,
        coefficients=ocean_pole_coefficients,
    )
    ocean = iers2010_ocean_loading(
        epochs,
        amplitudes=amplitudes,
        lags=lags,
        waves=waves,
        geocentre=ocean_geocentre,
        already_applied=already_applied,
    )

    with np.errstate(over="raise", invalid="raise", under="raise"):
        axes = np.stack((site.radial, site.east, site.north))
        if atmospheric_translation is not None:
            air = air + axes @ _tn36.ATMOSPHERIC_TRANSLATION
        # RotationTime splits the date at integral JD (noon).
        fraction = body.rotation.jd2 + 0.5
        if atmospheric_loading is not None and atmospheric_loading.time_scale == "utc":
            fraction = _utc_day_fraction(epochs)
        s1, s2 = _atmospheric_tides(axes, fraction, air)
        translation = None
        if cmc is not None:
            translation = _ocean_translation(epochs, ocean.waves, cmc) * u.m

    return StationDisplacement(
        solid_earth=body,
        ocean_loading=ocean,
        atmospheric_s1=s1 * u.m,
        atmospheric_s2=s2 * u.m,
        solid_pole=solid_pole,
        ocean_pole=ocean_pole,
        atmospheric_cm=air * u.m,
        atmospheric_loading=atmospheric_loading,
        atmospheric_translation=atmospheric_translation,
        ocean_cmc=None if cmc is None else cmc * u.m,
        ocean_translation=translation,
    )
