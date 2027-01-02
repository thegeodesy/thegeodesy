"""IERS pole tide displacements with the 2010 mean or 2018 secular pole."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal

import numpy as np

from thegeodesy import u
from thegeodesy.conventions import _pole2018, _tn36
from thegeodesy.data import OceanPoleGrid
from thegeodesy.gravity import spherical_frame
from thegeodesy.gravity._normal import _values
from thegeodesy.referencing import EarthOrientation, Epoch

_PoleModel = Literal["mean-2010", "secular-2018"]
# Clock conversions can displace an exact boundary by less than 0.08 ns.
_CLOCK_TOL = 4 * np.finfo(float).eps

# Eq. 7.29. Hp and K in metres per radian of polar motion.
_HP = np.sqrt(8 * np.pi / 15) * _tn36.OMEGA**2 * _tn36.RADIUS**4 / _tn36.GM_EARTH
_K = (
    4
    * np.pi
    * _tn36.G
    * _tn36.RADIUS
    * _tn36.SEA_DENSITY
    * _HP
    / (3 * _tn36.EQUATORIAL_GRAVITY)
)


@dataclass(frozen=True, slots=True, eq=False)
class PoleTideDisplacement:
    """One signed station displacement and the polar motion that drives it.

    Attributes
    ----------
    radial, north, east : pint.Quantity
        Local components in metres, positive outwards, northwards and
        eastwards. Each has the input epoch shape.
    latitude, longitude : pint.Quantity
        Geocentric latitude and east longitude in degrees in the ITRS.
    epochs : Epoch
        Original instants and time scale.
    pole_model : {'mean-2010', 'secular-2018'}
        Selected reference for the polar motion.
    polar_motion, reference_pole, wobble : pint.Quantity
        Absolute IERS (xp, yp), selected reference (xr, yr) and
        (m1, m2) in arcseconds. The last axis holds each pair. Positive
        yp points towards 90 degrees west and positive m2 towards 90 east.
    mean_pole : pint.Quantity
        Original name for the selected reference, including the secular
        pole when requested. Use ``reference_pole`` for either model.
    extrapolated : numpy.ndarray
        Boolean flags after J2010.0 for the mean pole, or outside the
        fitted years [J1900.0, J2018.0) for the secular pole.
    pole : EarthOrientation or None
        Source of interpolated coordinates, or None for supplied values.
    coefficients : numpy.ndarray or None
        Complex radial, north and east ocean coefficients at the station.
        None identifies the solid Earth pole tide.
    grid_sha256 : str or None
        Source digest for interpolated ocean coefficients, if used.
    edition : str
        Reference model for both responses.
    """

    edition: ClassVar[str] = "IERS Conventions (2010), TN 36, Table 7.7"
    radial: u.Quantity
    north: u.Quantity
    east: u.Quantity
    latitude: u.Quantity
    longitude: u.Quantity
    epochs: Epoch
    polar_motion: u.Quantity
    mean_pole: u.Quantity
    wobble: u.Quantity
    extrapolated: np.ndarray
    pole: EarthOrientation | None
    coefficients: np.ndarray | None
    grid_sha256: str | None
    pole_model: _PoleModel = field(init=False, default="mean-2010")

    @property
    def reference_pole(self) -> u.Quantity:
        """Selected reference coordinates (xr, yr) in arcseconds."""
        return self.mean_pole

    @property
    def xyz(self) -> u.Quantity:
        """ITRS displacement to add once, in metres with XYZ on the final axis."""
        basis = spherical_frame(self.latitude, self.longitude)
        local = np.stack(
            [_values(v, u.m) for v in (self.radial, self.north, self.east)], axis=-1
        )
        with np.errstate(over="raise", invalid="raise"):
            return (local @ basis) * u.m


@dataclass(frozen=True, slots=True, eq=False)
class _SecularDisplacement(PoleTideDisplacement):
    """Keep the working revision distinct from the published class label."""

    edition: ClassVar[str] = "IERS working revision 2018-02-01, Chapter 7, Eq. (21)"
    pole_model: _PoleModel = field(init=False, default="secular-2018")


def _secular_pole(tt):
    """Evaluate Eq. (21) in mas, using Julian years from J2000.0 TT."""
    years = ((tt.jd1 - 2451545.0) + tt.jd2) / 365.25
    x = _pole2018.X[0] + _pole2018.X[1] * years
    y = _pole2018.Y[0] + _pole2018.Y[1] * years

    # The source quotes observation years 1900 through 2017. Interpret
    # these as whole Julian years for the flag, without clipping the line.
    start = (tt.jd1 - 2415020.0) + tt.jd2
    end = (tt.jd1 - 2458120.0) + (tt.jd2 + 0.5)
    outside = (start < -_CLOCK_TOL) | (end >= -_CLOCK_TOL)
    return np.stack((x, y), axis=-1) * 1e-3, np.asarray(outside)


def _mean_pole(tt):
    """Evaluate Table 7.7 at the TT Julian epoch (footnote 9)."""
    # Test the boundaries on split dates before rounding to decimal years.
    if np.any((tt.jd1 - 2442779.0) + tt.jd2 < -_CLOCK_TOL):
        raise ValueError("The IERS 2010 mean pole starts at Julian epoch 1976.0")
    offset = (tt.jd1 - 2455198.0) + (tt.jd2 + 0.5)
    years = ((tt.jd1 - 2451545.0) + tt.jd2) / 365.25

    # The printed branches differ by 1 microarcsecond in y at the
    # join. Use the linear branch there as in IERS_CMP_2015, version 2010.
    def evaluate(rows):
        return np.stack(
            [np.polynomial.polynomial.polyval(years, row) for row in rows], axis=-1
        )

    mean = np.where(
        (offset >= -_CLOCK_TOL)[..., None],
        evaluate(_tn36.MEAN_POLE_LINEAR),
        evaluate(_tn36.MEAN_POLE_CUBIC),
    )
    return mean * 1e-3, np.asarray(offset > _CLOCK_TOL)


def _pole_utc(epochs):
    """Choose the UTC interpolation interval at historical clock steps."""
    utc = epochs.to_scale("utc")
    if epochs.scale == "utc":
        return utc

    # Before 1972, a positive fractional step combined with clock drift
    # can map the first nanoseconds of the new day back into the old day
    # in ERFA. Check the next midnight on the original continuous scale.
    near = (utc.jd1 < 2441318) & (utc.jd2 > 0.5 - 1 / 86400)
    if not np.any(near):
        return utc

    midnight = Epoch(utc.jd1[near] + 1, -0.5, scale="utc").to_scale(epochs.scale)
    offset = (epochs.jd1[near] - midnight.jd1) + (epochs.jd2[near] - midnight.jd2)
    # Only the overlapping nanoseconds need correction. The rate change
    # over this interval is smaller than one ulp of the day fraction.
    second = utc.jd2.copy()
    second[near] = np.where(
        offset >= -_CLOCK_TOL, 0.5 + np.maximum(offset, 0), second[near]
    )
    return Epoch(utc.jd1, second, scale="utc", history=utc.history)


def _motion(epochs, pole):
    if isinstance(pole, EarthOrientation):
        if pole.component != "pole":
            raise ValueError("Select a grid using polar motion quality flags")
        x, y = pole.pole(_pole_utc(epochs))
    elif isinstance(pole, tuple) and len(pole) == 2:
        x, y = (_values(angle, u.arcsec) for angle in pole)
    else:
        raise TypeError("Supply a pole grid or an angular pair (xp, yp)")
    if x.shape != epochs.shape or y.shape != epochs.shape:
        raise ValueError("Supply one polar motion pair per epoch")
    return np.stack((x, y), axis=-1)


def _interpolate(grid, lat, lon):
    """Bilinear R, N, E coefficients on the periodic half-degree mesh."""
    row = 2 * (lat + 89.75)
    col = 2 * (lon - 0.25)
    i = min(int(row), 358)
    j = int(np.floor(col))
    y, x = row - i, col - j

    def parallel(k):
        return (1 - x) * grid[k, j % 720] + x * grid[k, (j + 1) % 720]

    return (1 - y) * parallel(i) + y * parallel(i + 1)


def _station_coefficients(coefficients, lat, lon):
    if isinstance(coefficients, OceanPoleGrid):
        values = _interpolate(coefficients.coefficients, lat, lon)
        return values, coefficients.source_sha256
    if (
        not isinstance(coefficients, np.ndarray)
        or hasattr(coefficients, "units")
        or np.ma.is_masked(coefficients)
        or coefficients.dtype.kind != "c"
        or coefficients.shape != (3,)
    ):
        raise ValueError(
            "Supply an OceanPoleGrid or three complex R, N, E coefficients"
        )
    values = np.array(coefficients, dtype=complex, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Supply finite ocean pole coefficients")
    return values, None


def _solid(wobble, latitude, longitude):
    """Eq. 7.26 with geocentric latitude, north positive instead of south."""
    radial, north, east = spherical_frame(latitude, longitude)
    sin_phi, cos_phi = radial[2], north[2]
    sin_lon, cos_lon = -east[0], east[1]
    m1, m2 = np.moveaxis(wobble, -1, 0)
    along = m1 * cos_lon + m2 * sin_lon
    across = m1 * sin_lon - m2 * cos_lon
    components = (
        -33 * (2 * sin_phi * cos_phi) * along,
        -9 * (cos_phi**2 - sin_phi**2) * along,
        9 * sin_phi * across,
    )
    return np.stack(components, axis=-1) * 1e-3


def _ocean(wobble, coefficients, scale):
    """Eq. 7.29 with arcsecond inputs and scale in metres per radian."""
    m1, m2 = np.moveaxis(wobble, -1, 0) * (np.pi / 648000)
    gamma = _tn36.POLE_GAMMA
    real = m1 * gamma.real + m2 * gamma.imag
    imag = m2 * gamma.real - m1 * gamma.imag
    return scale * (
        real[..., None] * coefficients.real + imag[..., None] * coefficients.imag
    )


def _predict(
    latitude, longitude, epochs, pole, already_applied, pole_model, coefficients=None
):
    if already_applied is not False:
        raise ValueError("Confirm already_applied=False for the chosen pole tide")
    if not isinstance(epochs, Epoch) or not epochs.jd1.size:
        raise ValueError("Supply non-empty Epoch values")

    if not isinstance(pole_model, str) or pole_model not in (
        "mean-2010",
        "secular-2018",
    ):
        raise ValueError("Select pole_model='mean-2010' or 'secular-2018'")

    with np.errstate(over="raise", invalid="raise"):
        lat = _values(latitude, u.deg)
        lon = _values(longitude, u.deg)
        if lat.ndim or lon.ndim:
            raise ValueError("Supply scalar station angles")

        # Compare in the supplied units. Converting a grid endpoint
        # from gradians to degrees can move it one float outside.
        limit = 89.75 if isinstance(coefficients, OceanPoleGrid) else 90.0
        if abs(float(latitude.magnitude)) > (limit * u.deg).m_as(latitude.units):
            raise ValueError(f"Expected latitude within ±{limit:g} degrees")
        lat = np.clip(lat, -limit, limit)
        lon = lon % 360
        latitude, longitude = lat * u.deg, lon * u.deg

        tt = epochs.to_scale("tt")
        if pole_model == "secular-2018":
            reference, extrapolated = _secular_pole(tt)
            result = _SecularDisplacement
        else:
            reference, extrapolated = _mean_pole(tt)
            result = PoleTideDisplacement
        motion = _motion(epochs, pole)
        wobble = (motion - reference) * (1, -1)

        digest = None
        if coefficients is None:
            local = _solid(wobble, latitude, longitude)
        else:
            coefficients, digest = _station_coefficients(coefficients, lat, lon)
            local = _ocean(wobble, coefficients, _K)

    return result(
        *(component * u.m for component in np.moveaxis(local, -1, 0)),
        latitude=latitude,
        longitude=longitude,
        epochs=epochs,
        polar_motion=motion * u.arcsec,
        mean_pole=reference * u.arcsec,
        wobble=wobble * u.arcsec,
        extrapolated=extrapolated,
        pole=pole if isinstance(pole, EarthOrientation) else None,
        coefficients=coefficients,
        grid_sha256=digest,
    )


def iers2010_solid_pole_tide(
    latitude: u.Quantity,
    longitude: u.Quantity,
    epochs: Epoch,
    *,
    pole: EarthOrientation | tuple[u.Quantity, u.Quantity],
    already_applied: bool,
    pole_model: _PoleModel = "mean-2010",
) -> PoleTideDisplacement:
    r"""Predict the solid Earth pole tide at one terrestrial station.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Scalar geocentric latitude within ±90 degrees and east longitude
        in angular units in the ITRS. At a pole longitude selects the
        local meridian.
    epochs : Epoch
        One or more instants. Reference poles use TT Julian epochs.
        The published mean pole starts at J1976.0.
    pole : EarthOrientation or pair of pint.Quantity
        Grid selected with ``component="pole"`` or absolute IERS (xp, yp)
        angles, each matching the epoch shape. Positive xp points towards
        Greenwich and positive yp towards 90 degrees west. A grid uses
        linear interpolation at UTC and needs both bracketing midnights.
    already_applied : bool
        Confirm with False that the solid Earth pole tide is absent.
    pole_model : {'mean-2010', 'secular-2018'}, default 'mean-2010'
        Published TN 36 mean pole or the secular pole of the 1 February
        2018 working revision. Select the same model for both pole tides.

    Returns
    -------
    PoleTideDisplacement
        Signed radial, north and east metres at each epoch. Add the
        ``xyz`` displacement once to the ITRS station position. The ocean
        pole tide is separate.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, epochs, pole shape, model, grid coverage or history.
    FloatingPointError
        If conversion or response arithmetic overflows.

    Notes
    -----
    By default use the published mean pole of Table 7.7 [1]_ at the TT Julian
    epoch, as permitted in footnote 9. Use its linear branch at 2010.0
    as in the 2010 option of IERS_CMP_2015 [2]_. The printed branches
    differ by 1 microarcsecond in y there. Evaluate in double precision.
    Values after J2010.0 are marked as extrapolated.

    For ``secular-2018``, Eq. (21) of [3]_ gives the reference in mas
    for :math:`T` Julian years of 365.25 days since J2000.0 TT,

    .. math::

       x_r=55.0+1.677 T,\qquad y_r=320.5+3.460 T.

    The fit used observations from 1900 through 2017. For the
    extrapolation flag we interpret this as [J1900.0, J2018.0).
    The line is evaluated unchanged outside that interval.
    At pre-1972 fractional UTC steps, use the TT or TAI instant of
    midnight to resolve a possible overlap in the UTC interpolation
    intervals. Supplied UTC labels select their own civil day.

    With :math:`m_1=x_p-x_r`, :math:`m_2=y_r-y_p` in
    arcseconds, define :math:`A=m_1\cos\lambda+m_2\sin\lambda`.
    The first-order centrifugal potential is proportional to
    :math:`-\sin(2\phi) A` at latitude :math:`\phi` and longitude
    :math:`\lambda`. Its radial response and tangential derivatives
    give, in millimetres (Eqs. 7.22-26, reversing south to north),

    .. math::

       R=-33\sin(2\phi)A,\quad N=-9\cos(2\phi)A,\quad
       E=9\sin\phi (m_1\sin\lambda-m_2\cos\lambda).

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, section 7.1.4, pp. 114-116.
       https://www.iers.org/iers/en/publications/technicalnotes/tn36
    .. [2] IERS Conventions Centre. Chapter 7, IERS_CMP_2015,
       revision of 16 June 2015, model 2010.
       https://iers-conventions.obspm.fr/conventions_versions.php
    .. [3] IERS Conventions Centre (1 February 2018). Working Chapter 7,
       section 7.1.4, Eqs. (21), (25) and (26).
       https://iers-conventions.obspm.fr/content/chapter7/icc7.pdf

    Examples
    --------
    At J2000 this synthetic pole is 0.1 arcsecond from the mean along x.

    >>> from thegeodesy import u
    >>> from thegeodesy.earth import iers2010_solid_pole_tide
    >>> from thegeodesy.referencing import Epoch
    >>> tide = iers2010_solid_pole_tide(
    ...     45 * u.deg, 0 * u.deg, Epoch(2451545, scale="tt"),
    ...     pole=(0.155974 * u.arcsec, 0.346346 * u.arcsec),
    ...     already_applied=False)
    >>> round(float(tide.radial.m_as(u.mm)), 3)
    -3.3

    Keep the observed angles fixed and change only the reference pole.

    >>> secular = iers2010_solid_pole_tide(
    ...     45 * u.deg, 0 * u.deg, Epoch(2451545, scale="tt"),
    ...     pole=(0.155974 * u.arcsec, 0.346346 * u.arcsec),
    ...     already_applied=False, pole_model="secular-2018")
    >>> secular.reference_pole.m_as(u.mas).round(3).tolist()
    [55.0, 320.5]
    >>> round(float(secular.radial.m_as(u.mm)), 4)
    -3.3321
    """
    return _predict(latitude, longitude, epochs, pole, already_applied, pole_model)


def iers2010_ocean_pole_tide(
    latitude: u.Quantity,
    longitude: u.Quantity,
    epochs: Epoch,
    *,
    pole: EarthOrientation | tuple[u.Quantity, u.Quantity],
    coefficients: OceanPoleGrid | np.ndarray,
    already_applied: bool,
    pole_model: _PoleModel = "mean-2010",
) -> PoleTideDisplacement:
    r"""Predict displacement from ocean pole tide loading at one station.

    Parameters
    ----------
    latitude, longitude : pint.Quantity
        Scalar geocentric latitude within ±90 degrees and east longitude
        in angular units in the ITRS. The grid covers ±89.75 degrees.
    epochs : Epoch
        One or more instants. Reference poles use TT Julian epochs.
        The published mean pole starts at J1976.0.
    pole : EarthOrientation or pair of pint.Quantity
        Grid selected with ``component="pole"`` or absolute IERS (xp, yp)
        angles, each matching the epoch shape. Positive xp points towards
        Greenwich and positive yp towards 90 degrees west.
        Grid interpolation requires both bracketing UTC midnights.
    coefficients : OceanPoleGrid or numpy.ndarray
        Load ``thegeodesy.data.OceanPoleGrid(path)`` once and reuse it,
        or supply a complex array of shape (3,) for the station. Use
        dimensionless radial, north and east coefficients in that order,
        relative to the instantaneous centre of mass including the load.
    already_applied : bool
        Confirm with False that the ocean pole tide is absent.
    pole_model : {'mean-2010', 'secular-2018'}, default 'mean-2010'
        Published TN 36 mean pole or the secular pole of the 1 February
        2018 working revision. Select the same model for both pole tides.

    Returns
    -------
    PoleTideDisplacement
        Signed radial, north and east metres at each epoch. Add the
        ``xyz`` displacement once in the same origin convention. Solid
        Earth pole tide and ordinary ocean tidal loading are separate.

    Raises
    ------
    TypeError, ValueError
        For invalid angles, epochs, pole shape, model, coverage, coefficients
        or history.
    FloatingPointError
        If conversion or response arithmetic overflows.

    Notes
    -----
    The two models use the reference pole and extrapolation rules of
    :func:`iers2010_solid_pole_tide`. The 2018 revision [3]_ changes the
    reference in the wobble. The loading coefficients and scale remain
    the same.
    Interpolate each complex coefficient U bilinearly in latitude and
    periodic longitude, without extrapolating beyond the outer parallels.
    This interpolation is an implementation choice.

    For wobble in radians, Eq. 7.29 [1]_ gives each displacement as
    :math:`K\operatorname{Re}[(m_1-i m_2)(0.6870+0.0036i)U]`, with

    .. math::

       K=\frac{4\pi G a_E\rho_w}{3g_e}\sqrt{\frac{8\pi}{15}}
         \frac{\Omega^2 a_E^4}{GM}.

    Use Table 1.1, the nominal angular speed of Table 1.2 and seawater
    density 1025 kg/m³. This gives 5340.428562 m/rad. The IERS example
    [2]_ uses an older gravitational constant and the 2003 mean pole.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, sections 7.1.4-5, pp. 114-118.
       https://www.iers.org/iers/en/publications/technicalnotes/tn36
    .. [2] IERS Conventions Centre (1 June 2015). Desai ocean pole
       tide test run. https://iers-conventions.obspm.fr/chapter7.php
    .. [3] IERS Conventions Centre (1 February 2018). Working Chapter 7,
       sections 7.1.4-5, Eqs. (21), (25) and (29).
       https://iers-conventions.obspm.fr/content/chapter7/icc7.pdf

    Examples
    --------
    Use a synthetic, purely real radial coefficient at J2000.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import iers2010_ocean_pole_tide
    >>> from thegeodesy.referencing import Epoch
    >>> load = iers2010_ocean_pole_tide(
    ...     0 * u.deg, 0 * u.deg, Epoch(2451545, scale="tt"),
    ...     pole=(0.155974 * u.arcsec, 0.346346 * u.arcsec),
    ...     coefficients=np.array([0.1 + 0j, 0, 0]), already_applied=False)
    >>> round(float(load.radial.m_as(u.mm)), 4)
    0.1779

    >>> secular = iers2010_ocean_pole_tide(
    ...     load.latitude, load.longitude, load.epochs,
    ...     pole=tuple(load.polar_motion), coefficients=load.coefficients,
    ...     already_applied=False, pole_model="secular-2018")
    >>> round(float(secular.radial.m_as(u.mm)), 4)
    0.1794
    """
    if coefficients is None:
        raise ValueError("Supply ocean pole displacement coefficients")
    return _predict(
        latitude, longitude, epochs, pole, already_applied, pole_model, coefficients
    )
