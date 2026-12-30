"""Mass of concentric layers and the corresponding gravity correction."""

from typing import NamedTuple

import numpy as np
from scipy.integrate import trapezoid

from thegeodesy import u

from ._harmonics import _constant
from ._normal import _ACCEL, _values


class ShellMass(NamedTuple):
    """Mass integral and a comparison on a coarser radial grid.

    Attributes
    ----------
    mass : pint.Quantity
        Signed mass in kg integrated over all intervals.
    samples : int
        Number of radii including both endpoints.
    coarse_mass : pint.Quantity or None
        Mass in kg using every other sample starting at the inner
        radius and always retaining the outer radius. Two samples
        leave no interior point to omit and give ``None``.
    """

    mass: u.Quantity
    samples: int
    coarse_mass: u.Quantity | None


def shell_mass(radii, density):
    r"""Integrate a radial density profile over a spherical shell.

    Parameters
    ----------
    radii : pint.Quantity
        Strictly increasing one-dimensional array of at least two
        non-negative distances from the centre, in length units.
        Spacing may vary.
    density : pint.Quantity
        Density or signed density contrast in kg/m³ or equivalent units.
        Supply one value per radius or a scalar for uniform density.

    Returns
    -------
    ShellMass
        Mass in kg, sample count and a coarser integral for checking
        sensitivity to the radial spacing.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, shapes, non-finite data or invalid radii.
    FloatingPointError
        If the integral overflows or underflows in double precision.

    Notes
    -----
    Each surface of constant radius has uniform density. Apply the
    trapezoidal rule [1]_ to the entire integrand in

    .. math::

        M = 4\pi\int_{r_0}^{r_{n-1}} r^2 \rho(r)\,\mathrm{d}r .

    Only the supplied radial interval contributes [2]_. For smooth
    profiles on a uniform grid with an even number of intervals,
    halving the spacing typically quarters the leading error. The
    change from the coarse integral is a diagnostic. Both grids can
    miss the same narrow feature or lose precision when positive and
    negative contributions nearly cancel. With an odd number of intervals
    the last interval is unchanged on the coarse grid.

    References
    ----------
    .. [1] NIST Digital Library of Mathematical Functions, §3.5(i).
       https://dlmf.nist.gov/3.5.i
    .. [2] Trojanowicz, M., Kasprzak, M. and Jaworska, K. (2024).
       Determination of the Topography-Bounded Atmospheric Gravity
       Correction for the Area of Poland. Artificial Satellites, 59(2),
       equation (15). https://doi.org/10.2478/arsa-2024-0005

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.gravity import shell_mass
    >>> layer = shell_mass([1, 2, 3] * u.m, 1 * u.kg / u.m**3)
    >>> round(float(layer.mass.m_as(u.kg)), 3)
    113.097
    """
    radius = _values(radii, u.m)
    rho = _values(density, u.kg / u.m**3)
    if radius.ndim != 1 or radius.size < 2:
        raise ValueError("Supply a vector of at least two radii")
    if radius[0] < 0 or np.any(np.diff(radius) <= 0):
        raise ValueError("Supply strictly increasing non-negative radii")
    if rho.ndim and rho.shape != radius.shape:
        raise ValueError("Supply a scalar density or one value per radius")

    with np.errstate(all="raise"):
        integrand = rho * radius**2
        mass = 4 * np.pi * trapezoid(integrand, radius)
        coarse = None
        if radius.size > 2:
            keep = np.arange(radius.size) % 2 == 0
            keep[-1] = True
            coarse = 4 * np.pi * trapezoid(integrand[keep], radius[keep]) * u.kg

    return ShellMass(mass * u.kg, radius.size, coarse)


def mass_correction(mass, *, evaluation_radius, gravitational_constant):
    r"""Return the inward gravity correction for a specified mass difference.

    Parameters
    ----------
    mass : pint.Quantity
        Signed scalar mass difference in kg or equivalent units.
    evaluation_radius : pint.Quantity
        Positive distance from the centre, scalar or array in length units.
    gravitational_constant : pint.Quantity
        Positive scalar Newtonian constant G in units of m³/(kg s²).

    Returns
    -------
    pint.Quantity
        Correction in m/s² with the shape of the evaluation radius.
        A positive mass gives a positive correction.

    Raises
    ------
    TypeError, ValueError
        For incompatible units, shapes, non-finite values or non-positive
        radius or G.
    FloatingPointError
        If an intermediate value or result overflows or underflows in
        double precision.

    Notes
    -----
    The correction is :math:`G \Delta M / r^2`. In a spherical atmospheric
    model the reference field counts the entire atmosphere as enclosed.
    Use the mass above the station as :math:`\Delta M` to obtain the term
    added to a gravity anomaly [1]_. A spherical shell itself exerts
    zero attraction at an interior point.

    References
    ----------
    .. [1] Trojanowicz, M., Kasprzak, M. and Jaworska, K. (2024).
       Artificial Satellites, 59(2), equations (2) to (4).
       https://doi.org/10.2478/arsa-2024-0005

    Examples
    --------
    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import constants
    >>> from thegeodesy.gravity import mass_correction
    >>> dg = mass_correction(1e15 * u.kg, evaluation_radius=6400 * u.km,
    ...                      gravitational_constant=constants.G)
    >>> round(float(dg.m_as(u.uGal)), 4)
    0.1629
    """
    delta = _values(mass, u.kg)
    radius = _values(evaluation_radius, u.m)
    g = _constant(gravitational_constant, u.m**3 / (u.kg * u.s**2))
    if delta.ndim:
        raise ValueError("Supply a scalar mass difference")
    if np.any(radius <= 0):
        raise ValueError("Supply a positive evaluation radius")

    with np.errstate(all="raise"):
        return u.Quantity(g * delta / radius**2, _ACCEL)
