"""Rotating oblate equipotentials and their external normal zonals."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.optimize import brentq
from scipy.special import hyp2f1

from thegeodesy.geometry import Ellipsoid
from thegeodesy.metrology import magnitude_in, u

_GM = u.m**3 / u.s**2
_RATE = u.rad / u.s


def _scalar(value, unit):
    number = magnitude_in(value, unit)
    if np.ndim(number) or not np.isrealobj(number) or not np.isfinite(number):
        raise ValueError("Expected a finite scalar parameter")
    return float(number)


def _parameters(gm, omega):
    mass, rate = _scalar(gm, _GM), _scalar(omega, _RATE)
    if mass <= 0 or rate < 0 or omega.to_base_units().units != _RATE:
        raise ValueError("Supply positive GM and a nonnegative angular rate")
    return mass, rate


def _q_scaled(t2):
    # q(t)/t^3. Expanding atan(t) gives coefficients
    # (-1)^k 2(k+1)/[(2k+3)(2k+5)]. Avoid cancelling terms in 1/t.
    return 2 / 15 * hyp2f1(1.5, 2, 3.5, -t2)


def _q_prime_scaled(t2):
    # Auxiliary q' divided by t^2. The leading coefficient is 2/5.
    return 2 / 5 * hyp2f1(1.5, 1, 3.5, -t2)


def _j2(e2, rotation):
    d = 1 - e2
    return (e2 - 2 * rotation * d**1.5 / (15 * _q_scaled(e2 / d))) / 3


@dataclass(frozen=True, slots=True, init=False)
class LevelEllipsoid:
    r"""Uniformly rotating normal field on a specified geometric ellipsoid.

    Parameters
    ----------
    surface : thegeodesy.geometry.Ellipsoid
        Oblate reference surface. A sphere requires zero rotation.
    gm : pint.Quantity
        Positive gravitational parameter in volume per time squared.
    omega : pint.Quantity
        Nonnegative angular velocity about the minor axis, e.g. rad/s.

    Raises
    ------
    ValueError
        For nonphysical parameters or nonpositive equatorial gravity.

    Notes
    -----
    Parameters are conventional constants. With semi-axes :math:`a,b`,
    eccentricity :math:`e`, :math:`t=ae/b` and :math:`m=\omega^2a^2b/GM`,

    .. math::

       q(t) = [(1+3/t^2)\arctan t-3/t]/2,\qquad
       J_2 = \frac{e^2}{3}\left(1-\frac{2mt}{15q(t)}\right).

    Evaluate the regular series for :math:`q/t^3` near the sphere.
    The reference surface specifies neither a coordinate frame nor a
    gravity model's expansion radius.

    References
    ----------
    Moritz, H. (2000). Geodetic Reference System 1980. Journal of
    Geodesy 74, 128-133. https://doi.org/10.1007/s001900050278

    Examples
    --------
    >>> from thegeodesy.gravity import GRS80
    >>> from thegeodesy import u
    >>> round(float(GRS80.b.m_as(u.m)), 4)
    6356752.3141
    >>> round(GRS80.zonal(4), 15)
    -2.370912219e-06
    """

    surface: Ellipsoid
    _gm: float
    _omega: float
    _j2: float

    def __init__(self, surface, gm, omega):
        if not isinstance(surface, Ellipsoid):
            raise TypeError("Expected a geometric Ellipsoid")
        mass, rate = _parameters(gm, omega)
        if rate and not surface.flattening:
            raise ValueError("A spherical model requires zero rotation")
        object.__setattr__(self, "surface", surface)
        object.__setattr__(self, "_gm", mass)
        object.__setattr__(self, "_omega", rate)
        if self.e2 >= 1 or not self.m * (1 + self._ratio / 6) < 1:
            raise ValueError("Invalid shape or nonpositive equatorial gravity")
        rotation = rate**2 * float(self.a.magnitude) ** 3 / mass
        object.__setattr__(self, "_j2", float(_j2(self.e2, rotation)))

    @classmethod
    def from_j2(cls, name, body, a, gm, omega, j2):
        """Solve for the surface flattening given a dynamical form factor.

        Parameters
        ----------
        name, body : str
            Surface identifier and central body.
        a, gm, omega : pint.Quantity
            Equatorial radius, gravitational parameter and angular velocity.
        j2 : float
            Dimensionless unnormalised coefficient in [0, 1/3).

        Returns
        -------
        LevelEllipsoid
            The oblate solution of the defining equation in squared
            eccentricity. Raise ValueError if the solution is inadmissible.
        """
        if isinstance(j2, bool) or not isinstance(j2, Real) or not 0 <= j2 < 1 / 3:
            raise ValueError("Expected a dimensionless J2 in [0, 1/3)")
        mass, rate = _parameters(gm, omega)
        radius = _scalar(a, u.m)
        if radius <= 0:
            raise ValueError("Expected a positive equatorial radius")
        rotation = rate**2 * radius**3 / mass
        e2 = brentq(
            lambda x: _j2(x, rotation) - j2, 0, np.nextafter(1.0, 0.0), xtol=1e-300
        )
        f = float(e2 / (1 + np.sqrt(1 - e2)))
        field = cls(Ellipsoid(name, body, a, f), gm, omega)
        # Retain the defining value, including an exactly zero quadrupole.
        object.__setattr__(field, "_j2", float(j2))
        return field

    @property
    def a(self):
        """Equatorial radius in metres."""
        return self.surface.semi_major_axis

    @property
    def b(self):
        """Polar radius in metres."""
        return self.a * (1 - self.surface.flattening)

    @property
    def gm(self):
        """Gravitational parameter in cubic metres per second squared."""
        return self._gm * _GM

    @property
    def omega(self):
        """Angular velocity in radians per second."""
        return self._omega * _RATE

    @property
    def e2(self):
        """Squared first eccentricity."""
        return self.surface.eccentricity_squared

    @property
    def m(self):
        """Dimensionless rotational parameter omega squared times a²b/GM."""
        return float(self._omega**2 * self.a.magnitude**2 * self.b.magnitude / self._gm)

    @property
    def _ratio(self):
        t2 = self.e2 / (1 - self.e2)
        return _q_prime_scaled(t2) / _q_scaled(t2)

    @property
    def j2(self):
        """Dimensionless dynamical form factor."""
        return self._j2

    @property
    def surface_potential(self):
        r"""Constant gravity potential in square metres per second squared.

        :math:`U_0=(GM/a)\arcsin(e)/e+\omega^2 a^2/3`, with the limiting
        ratio one on a sphere. Includes the centrifugal term.
        """
        e = np.sqrt(self.e2)
        a = float(self.a.magnitude)
        value = (
            self._gm / a * (np.arcsin(e) / e if e else 1) + self._omega**2 * a**2 / 3
        )
        return value * u.m**2 / u.s**2

    def zonal(self, degree):
        r"""Return the dimensionless unnormalised normal zonal of even degree.

        Supply a nonnegative even integer :math:`2n`. The potential uses
        :math:`-J_{2n}P_{2n}` including :math:`J_0=-1`. For positive n,

        .. math::

           J_{2n}=(-1)^{n+1}\frac{3e^{2n-2}[(1-n)e^2+5nJ_2]}
                                    {(2n+1)(2n+3)}.
        """
        if (
            not isinstance(degree, Integral)
            or isinstance(degree, bool)
            or degree < 0
            or degree % 2
        ):
            raise ValueError("Expected a nonnegative even degree")
        n = int(degree) // 2
        if n == 1:
            return self.j2
        if n == 0:
            return -1.0
        return float(self._scaled_zonal(n, self.e2))

    def _scaled_zonal(self, n, ratio):
        """Normal zonal with the eccentricity power replaced by ratio**(n-1)."""
        return (
            (-1) ** (n + 1)
            * 3
            * ratio ** (n - 1)
            * ((1 - n) * self.e2 + 5 * n * self.j2)
            / ((2 * n + 1) * (2 * n + 3))
        )

    @property
    def equatorial_gravity(self):
        """Magnitude of normal gravity at the equator, in m/s²."""
        a, b = float(self.a.magnitude), float(self.b.magnitude)
        return (
            self._gm / (a * b) * (1 - self.m - self.m * self._ratio / 6) * u.m / u.s**2
        )

    @property
    def polar_gravity(self):
        """Magnitude of normal gravity at either pole, in m/s²."""
        return (
            self._gm
            / float(self.a.magnitude) ** 2
            * (1 + self.m * self._ratio / 3)
            * u.m
            / u.s**2
        )

    @property
    def gravity_flattening(self):
        """Polar minus equatorial gravity, divided by equatorial gravity."""
        return float(
            self.polar_gravity.magnitude / self.equatorial_gravity.magnitude - 1
        )

    @property
    def somigliana_constant(self):
        """Dimensionless b times polar gravity over a times equatorial gravity, less one."""
        return (1 - self.surface.flattening) * (1 + self.gravity_flattening) - 1

    def compare_gravity(self, evaluation, *, reference_point=None):
        """Compare gravity magnitudes at the observation or a specified point.

        Parameters
        ----------
        evaluation : HarmonicEvaluation
            Observed model field, including the same centrifugal convention
            and angular rate as this reference.
        reference_point : tuple of pint.Quantity, optional
            Geocentric latitude, east longitude and positive radius, in
            angular and length units, in the same body-fixed frame as the
            evaluation. Supply matching observation shapes or scalars.
            Defaults to the observation coordinates. No automatic height
            continuation, frame transformation or datum correction is applied.

        Returns
        -------
        GravityComparison
            Gravity and closed-form normal gravity magnitudes, both points
            and the reference ellipsoid. The signed difference is gravity
            minus normal gravity, not a radial disturbance or a first-order
            spherical anomaly.

        Examples
        --------
        >>> from thegeodesy.numerics import Harmonics
        >>> from thegeodesy.gravity import evaluate_harmonics
        >>> sphere = LevelEllipsoid(Ellipsoid("sphere", "test", 2*u.m, 0),
        ...                        20*u.m**3/u.s**2, 0*u.rad/u.s)
        >>> field = evaluate_harmonics(Harmonics([1], [0]), 0*u.rad, 0*u.rad,
        ...     2*u.m, gm=sphere.gm, reference_radius=sphere.a)
        >>> float(sphere.compare_gravity(field).difference.m_as(u.m/u.s**2))
        0.0
        """
        from ._comparison import _compare_gravity

        return _compare_gravity(self, evaluation, reference_point)

    @property
    def mean_gravity(self):
        r"""Area mean from the flux of normal gravity over the ellipsoid.

        The inward flux is :math:`4\pi GM(1-2m/3)`. Divide by the
        oblate surface area, using the analytic limit at zero eccentricity.
        """
        e = np.sqrt(self.e2)
        area_factor = 1 + (1 - self.e2) * (np.arctanh(e) / e if e else 1)
        return (
            2
            * self._gm
            * (1 - 2 * self.m / 3)
            / (float(self.a.magnitude) ** 2 * area_factor)
            * u.m
            / u.s**2
        )


# GRS80 uses the defining J2, including GM of the atmosphere (Moritz, 2000).
_RATE_EARTH = 7.292115e-5 * _RATE
GRS80 = LevelEllipsoid.from_j2(
    "GRS80", "Earth", 6378137 * u.m, 3986005e8 * _GM, _RATE_EARTH, 0.00108263
)


def _earth(name, a, rf, gm):
    return LevelEllipsoid(
        Ellipsoid(name, "Earth", a * u.m, 1 / rf), gm * _GM, _RATE_EARTH
    )


# WGS 84 defining parameters (NGA, TR8350.2). Preserve the named PZ-90.11
# and GSK-2011 parameter sets used by PyGeoid for reproducible calculations.
WGS84 = _earth("WGS84", 6378137.0, 298.257223563, 3986004.418e8)
PZ90 = _earth("PZ-90.11", 6378136.0, 298.25784, 3986004.418e8)
GSK2011 = _earth("GSK-2011", 6378136.5, 298.2564151, 3986004.415e8)
