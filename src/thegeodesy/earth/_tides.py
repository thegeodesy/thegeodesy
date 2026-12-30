"""Instantaneous in-phase response to the direct degree-two tide."""

from collections.abc import Mapping
from inspect import getattr_static
from typing import NamedTuple

import numpy as np
import pint

from thegeodesy import u
from thegeodesy.conventions import iers2010
from thegeodesy.gravity import TidalField, spherical_frame
from thegeodesy.gravity._normal import _ACCEL, _POT, _latitude, _values

_H = float(iers2010.h2)
_L = float(iers2010.l2)
_K = float(iers2010.k2)


def love_shida(latitude=None):
    r"""Return the in-phase degree-two radial and transverse displacement numbers.

    Parameters
    ----------
    latitude : pint.Quantity, optional
        Geocentric latitude in angular units, between -90 and 90 degrees.
        Omit to obtain the nominal constants without latitude corrections.

    Returns
    -------
    h2, l2 : float or numpy.ndarray
        Dimensionless Love and Shida numbers in the shape of the latitude.

    Raises
    ------
    TypeError, ValueError
        For missing angular units or invalid latitudes.

    Notes
    -----
    The latitude terms in the first step of the IERS model [1]_ give
    :math:`h_2=0.6078-0.0006 P_2(\sin\phi)` and
    :math:`l_2=0.0847+0.0002 P_2(\sin\phi)`, with
    :math:`P_2(x)=(3x^2-1)/2`. These omit frequency and phase corrections.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       Technical Note 36, section 7.1.1, pp. 103-105, Table 7.2.
       https://www.iers.org/fileadmin/SharedDocs/Publikationen/EN/IERS/Publications/tn/TechnNote36/tn36_099.pdf

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import love_shida
    >>> h, l = love_shida([0, 90] * u.deg)
    >>> h.round(4).tolist()
    [0.6081, 0.6072]
    """
    if latitude is None:
        return _H, _L

    p2 = (3 * np.sin(_latitude(latitude)) ** 2 - 1) / 2
    return _H - 0.0006 * p2, _L + 0.0002 * p2


class TideResponse(NamedTuple):
    """Instantaneous changes at the surface in the input field's site order.

    ``deformation_potential`` is the induced potential alone in m²/s².
    ``displacement`` has north, east and outward radial components in
    metres on the last axis. ``gravity`` is the inward variation in m/s².
    ``tilt`` gives north and east components of the downward plumb direction
    relative to the surface in radians on the last axis. ``geoid`` and
    ``physical_height`` are changes in metres, positive upwards.
    """

    deformation_potential: u.Quantity
    displacement: u.Quantity
    gravity: u.Quantity
    tilt: u.Quantity
    geoid: u.Quantity
    physical_height: u.Quantity

    def tilt_along(self, azimuth):
        r"""Project plumb-line tilt along a directed survey line.

        Parameters
        ----------
        azimuth : pint.Quantity
            Clockwise angle from geocentric north towards east. Angular
            values broadcast against the site shape.

        Returns
        -------
        pint.Quantity
            Tilt towards the line end in radians,
            :math:`t_N\cos A + t_E\sin A`.

        Raises
        ------
        TypeError, ValueError
            For an invalid angle or incompatible shapes.
        """
        angle = _values(azimuth, u.rad)
        return self.tilt[..., 0] * np.cos(angle) + self.tilt[..., 1] * np.sin(angle)

    def physical_height_difference(self, azimuth, length):
        r"""Estimate the change in end height minus start height on a short line.

        Parameters
        ----------
        azimuth : pint.Quantity
            Clockwise angle from geocentric north at the start.
        length : pint.Quantity
            Non-negative horizontal distance. The two arguments broadcast
            against the site shape.

        Returns
        -------
        pint.Quantity
            Change in the physical height difference in metres. A positive
            tilt towards the end decreases its height relative to the start.

        Raises
        ------
        TypeError, ValueError
            For an invalid angle, distance or incompatible shapes.

        Notes
        -----
        Hold tilt, gravity and response factors fixed along the line.
        The first-order change is :math:`-L(t_N\cos A + t_E\sin A)`.
        For longer lines evaluate both endpoints at the same epoch.
        """
        distance = _values(length, u.m)
        if np.any(distance < 0):
            raise ValueError("Line length must be non-negative")
        return -distance * self.tilt_along(azimuth).m_as(u.rad) * u.m


def _labelled(value):
    """Recognise units before a labelled array drops them in __array__."""
    if type(value) in (float, int):
        return False

    # A table row called "unit" can be visible through __getattr__.
    # Look for actual unit attributes, including those on the wrapped data.
    attrs = getattr(value, "attrs", None)
    if (
        getattr_static(value, "unit", None) is not None
        or getattr_static(value, "units", None) is not None
        or (isinstance(attrs, Mapping) and ("unit" in attrs or "units" in attrs))
    ):
        return True
    if not hasattr(value, "__array__") or isinstance(value, (np.ndarray, np.generic)):
        return False
    data = getattr(value, "data", None)
    if (
        getattr_static(data, "unit", None) is not None
        or getattr_static(data, "units", None) is not None
    ):
        return True
    if np.ma.is_masked(data):
        raise ValueError("Supply unmasked real response factors")
    return False


def _check_plain(value):
    # Inspect elements before NumPy can promote flags or strip masks and units.
    if _labelled(value):
        raise TypeError("Supply the complete vector as one dimensionless quantity")
    if isinstance(value, (bool, np.bool_, str, bytes)) or np.ma.is_masked(value):
        raise ValueError("Supply unmasked real response factors")
    if isinstance(value, memoryview) or hasattr(value, "__array__"):
        if np.asarray(value).dtype.kind not in "iuf":
            raise ValueError("Supply unmasked real response factors")
    elif hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        for item in value:
            _check_plain(item)


def _response_factors(value):
    """Validate dimensionless response numbers before any broadcasting."""
    if isinstance(value, pint.Quantity):
        if not isinstance(value, u.Quantity):
            raise TypeError("Use the shared registry for response factors")
        if u.Quantity(1.0, value.units).to_base_units().units != u.dimensionless:
            raise ValueError("Supply dimensionless response factors")
        return _values(value, u.dimensionless)
    _check_plain(value)
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Supply unmasked real response factors")
    values = raw.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Supply finite response factors")
    return values


def _factor(value, shape):
    return np.broadcast_to(_response_factors(value), shape)


def tide_response(
    field,
    *,
    gravity,
    h2=_H,
    l2=_L,
    k2=_K,
    gravimetric_factor=None,
    diminishing_factor=None,
    pole_longitude=None,
):
    r"""Evaluate instantaneous surface changes from a direct degree-two tide.

    Parameters
    ----------
    field : TidalField
        Result of `thegeodesy.gravity.degree_two_tide` at non-zero
        geocentric positions in Earth-fixed axes.
    gravity : pint.Quantity
        Positive reference gravity in acceleration units.
    h2, l2, k2 : array_like, optional
        Dimensionless radial, horizontal and potential response numbers.
        Defaults are 0.6078, 0.0847 and 0.29525. The last applies the
        elastic zonal value to all orders as a spherical approximation.
        Pass the pair from `love_shida` for latitude-dependent displacements.
        Set all three to zero for a rigid Earth.
    gravimetric_factor, diminishing_factor : array_like, optional
        Override the factors for inward gravity and for both tilt and
        physical height independently. Omit to derive them from h2 and k2.
        All factors and gravity must broadcast to the field shape.
        Supply unmasked real numbers or a single dimensionless quantity
        per array from the shared registry. Boolean flags are invalid.
    pole_longitude : pint.Quantity, optional
        East longitude selecting the local meridian on the rotation axis,
        default zero. Ignored off the axis.

    Returns
    -------
    TideResponse
        Signed effects at each site, before any observation correction.

    Raises
    ------
    TypeError, ValueError
        For invalid units, non-finite inputs, incompatible shapes,
        non-positive gravity or a station at the geocentre.

    Notes
    -----
    Let :math:`V` be the direct potential, :math:`r` the site radius,
    :math:`g` the reference gravity and :math:`\mathbf a_t` the north
    and east components of :math:`\nabla V`. The radial and transverse
    displacements are :math:`h_2 V/g` and :math:`l_2 r\mathbf a_t/g`.
    For :math:`r=R_e` and :math:`g=GM_\oplus/R_e^2` these give the
    in-phase term of IERS equation (7.5) [1]_. Axes are geocentric.

    At the surface the induced potential is :math:`k_2 V`. Its external
    radial power is -3, while the direct term has power 2. Including the
    change in background gravity at the displaced site gives the factor
    :math:`\delta=1+h_2-3k_2/2` [2]_. Inward gravity changes by
    :math:`-\delta\,\partial_r V`, positive for increased attraction.

    Geoid height changes by :math:`(1+k_2)V/g`. Subtracting this from
    radial displacement gives :math:`-\beta V/g` for physical height,
    with :math:`\beta=1+k_2-h_2`. The corresponding tilt is
    :math:`\beta\mathbf a_t/g` for locally constant coefficients [2]_.
    A supplied :math:`\beta` replaces this last combination in both
    outputs, so height need no longer equal displacement minus geoid.
    The model excludes phase lags, frequency corrections, loading and
    permanent tide system conversions.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       Technical Note 36, sections 6.2 and 7.1.1, Tables 6.3 and 7.2,
       equation (7.5). https://iers-conventions.obspm.fr/conventions/content/tn36.pdf
    .. [2] Agnew, D. C. (2007). Earth Tides. Treatise on Geophysics,
       section 3.06.3.1.1, equations (13)-(16).
       https://booksite.elsevier.com/brochures/geophysics/PDFs/00056.pdf

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import degree_two_tide
    >>> from thegeodesy.earth import tide_response
    >>> body = ([0, 100, 0]*u.m, 10000*u.m**3/u.s**2)
    >>> field = degree_two_tide([1, 0, 0]*u.m, {"source": body})
    >>> change = tide_response(field, gravity=10*u.m/u.s**2)
    >>> round(float(change.physical_height.m_as(u.mm)), 6)
    0.343725
    """
    if not isinstance(field, TidalField):
        raise TypeError("Expected a direct degree-two tidal field")
    xyz = _values(field.position, u.m)
    v = _values(field.potential, _POT)
    acceleration = _values(field.gradient, _ACCEL)
    radius = np.hypot.reduce(xyz, axis=-1)
    g = np.broadcast_to(_values(gravity, _ACCEL), v.shape)
    if np.any(radius == 0) or np.any(g <= 0):
        raise ValueError("Supply positive station radius and reference gravity")

    # Longitude fixes both transverse directions at a pole.
    x, y, z = np.moveaxis(xyz, -1, 0)
    equatorial = np.hypot(x, y)
    meridian = 0.0 if pole_longitude is None else _values(pole_longitude, u.rad)
    longitude = np.where(
        equatorial == 0, np.broadcast_to(meridian, v.shape), np.arctan2(y, x)
    )
    latitude = np.arctan2(z, equatorial)
    frame = spherical_frame(latitude * u.rad, longitude * u.rad)
    outward, north, east = np.moveaxis(
        np.einsum("...ij,...j->...i", frame, acceleration), -1, 0
    )

    h, shida, k = (_factor(q, v.shape) for q in (h2, l2, k2))
    delta = (
        1 + h - 1.5 * k
        if gravimetric_factor is None
        else _factor(gravimetric_factor, v.shape)
    )
    beta = (
        1 + k - h
        if diminishing_factor is None
        else _factor(diminishing_factor, v.shape)
    )

    height = v / g
    transverse = shida * radius / g
    displacement = np.stack(
        (transverse * north, transverse * east, h * height), axis=-1
    )
    tilt = (beta / g)[..., None] * np.stack((north, east), axis=-1)
    return TideResponse(
        k * v * _POT,
        displacement * u.m,
        -delta * outward * _ACCEL,
        tilt * u.rad,
        (1 + k) * height * u.m,
        -beta * height * u.m,
    )
