"""Topocentric Cartesian coordinates in a specified body-fixed frame."""

from dataclasses import dataclass, replace

import numpy as np

from thegeodesy.metrology import Quantity, propagate, u

from ._position import Position, _exact, _measurement, _sincos


def _vector(value):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity) or value.nominal.shape != (3,):
        raise TypeError("Supply three vector components with units")
    q = value.nominal
    if (q - q).units != q.units:
        raise ValueError("Use linear vector units")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class LocalFrame:
    """Resolve positions and free vectors on local ellipsoid axes.

    Parameters
    ----------
    origin : Position
        Dated Cartesian origin. Its coordinate responses affect the
        translation and the orientation of the axes. At a pole only
        axial uncertainty is supported.
    axes : {'ENU', 'NED'}, optional
        East, north, up (default) or north, east, down. Both orders are
        right-handed. Up follows the outward ellipsoid normal.
    pole_longitude : pint.Quantity, optional
        At either rotation pole, give the meridian defining east as an
        exact scalar angle within ±180°. Omit elsewhere.

    Raises
    ------
    TypeError, ValueError
        For an invalid origin, ambiguous polar orientation or unknown axes.

    Notes
    -----
    For geodetic latitude φ and east longitude λ, the east unit vector is
    (-sin λ, cos λ, 0). Up is (cos φ cos λ, cos φ sin λ, sin φ) and
    north is up cross east. This is a three-dimensional rigid change of
    basis. Over long baselines, the up coordinate includes curvature.

    Examples
    --------
    >>> from thegeodesy.geometry import Ellipsoid
    >>> from thegeodesy.referencing import Epoch
    >>> earth = Ellipsoid("sphere","Earth",6371*u.km,0)
    >>> origin = Position([6371,0,0]*u.km,earth,"F",Epoch(2451545,scale="tt"))
    >>> frame = LocalFrame(origin)
    >>> frame.position([2,3,4]*u.m).xyz.nominal.m_as(u.m).tolist()
    [6371004.0, 2.0, 3.0]
    """

    origin: Position
    axes: str = "ENU"
    pole_longitude: u.Quantity | None = None

    def __post_init__(self):
        if not isinstance(self.origin, Position):
            raise TypeError("Supply a dated Position")
        if not isinstance(self.axes, str) or self.axes not in ("ENU", "NED"):
            raise ValueError("Choose ENU or NED axes")
        pole = not self.origin.xyz.nominal.magnitude[:2].any()
        if pole != (self.pole_longitude is not None):
            raise ValueError("Specify a meridian only at a pole, where it is required")
        if pole:
            lon = _exact(self.pole_longitude, u.rad)
            quarter = (0.25 * u.rev).m_as(self.pole_longitude.units)
            raw = self.pole_longitude.magnitude
            if lon.ndim or abs(raw) > 2 * quarter:
                raise ValueError("Expected a scalar meridian within ±180 degrees")
            if abs(raw) in (quarter, 2 * quarter):
                lon = np.copysign(np.pi / 2 if abs(raw) == quarter else np.pi, raw)
            object.__setattr__(self, "pole_longitude", float(lon) * u.rad)
        # The geodetic normal must exist even if no point is transformed.
        _ = self.origin.geodetic

    @property
    def matrix(self):
        """Return the nominal 3 by 3 Cartesian-to-local rotation, axes as rows."""
        return self._basis()[0]

    @property
    def matrix_derivatives(self):
        """Return two 3 by 3 derivatives per radian, latitude then longitude.

        At a pole these are the limits along the prescribed meridian.
        The meridian itself is fixed.
        """
        return self._basis()[1:]

    def _basis(self):
        phi, lam, _ = self.origin.geodetic
        s, c = _sincos(float(phi.nominal.magnitude))
        lon = lam.nominal if self.pole_longitude is None else self.pole_longitude
        y, x = _sincos(float(lon.m_as(u.rad)))
        east = np.array([-y, x, 0])
        up = np.array([c * x, c * y, s])
        north = np.cross(up, east)

        def rows(e, n, u):
            return np.array([e, n, u] if self.axes == "ENU" else [n, e, -u])

        return (
            rows(east, north, up),
            rows(np.zeros(3), -up, north),
            rows([-x, -y, 0], -s * east, c * east),
        )

    def rotate(self, vector, *, inverse=False):
        """Rotate a free vector without translating it.

        Parameters
        ----------
        vector : Quantity or pint.Quantity
            Three components with common linear units, in Cartesian order.
        inverse : bool, optional
            If True, convert local components to Cartesian. Default False.

        Returns
        -------
        Quantity
            Three components in the original units. Propagate both terms
            of d(R v) = R dv + dR v, including shared sources.
        """
        if not isinstance(inverse, bool):
            raise TypeError("Specify a Boolean direction")
        q = _vector(vector)
        rotation, dphi, dlam = self._basis()
        if inverse:
            rotation, dphi, dlam = rotation.T, dphi.T, dlam.T
        x = q.nominal.magnitude
        phi, lam, _ = self.origin.geodetic
        return propagate(
            (rotation @ x) * q.nominal.units,
            (q, rotation),
            (phi, dphi @ x[:, None]),
            (lam, dlam @ x[:, None]),
        )

    def offset(self, target):
        """Return the target minus origin in local axes, in metres.

        Supply a Position on the same ellipsoid, in the same frame
        and at the same coordinate epoch. Raise ValueError on mismatch.
        The returned Quantity has three ordered components.
        """
        if not isinstance(target, Position):
            raise TypeError("Supply a dated Position")
        if (
            target.ellipsoid != self.origin.ellipsoid
            or target.frame != self.origin.frame
            or target.epoch != self.origin.epoch
        ):
            raise ValueError("Match origin and target ellipsoid, frame and epoch")
        return self.rotate(target.xyz - self.origin.xyz)

    def position(self, offset):
        """Return a Position at a given local displacement from the origin.

        Supply a three-component length as a Quantity or pint.Quantity,
        in local axis order. The origin fixes the frame and epoch.
        """
        delta = self.rotate(_measurement(offset, u.m, (3,)), inverse=True)
        return replace(self.origin, xyz=self.origin.xyz + delta)
