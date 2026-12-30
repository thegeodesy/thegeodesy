"""Normal gravitational coefficients in a model's harmonic basis."""

import numpy as np

from thegeodesy.metrology import u
from thegeodesy.numerics import Harmonics, harmonic_index, harmonic_size
from thegeodesy.numerics._legendre import _band

from ._harmonics import _constant
from ._level import _GM, GRS80, LevelEllipsoid


def _terms(field, mass, radius, first, last):
    """Yield packed indices and normal coefficients for the selected band."""
    first_even = first + first % 2
    if first_even > last or (first_even > 0 and not field.e2):
        return
    scale = field.gm.magnitude / mass
    if first == 0:
        yield 0, scale
    if not field.e2 or last < 2:
        return

    ratio = field.a.magnitude / radius
    limits = np.finfo(float)
    for n in range(max(2, first_even), last + 1, 2):
        zonal = field.zonal(n)
        if (
            n > 2
            and ratio > 1
            and (abs(zonal) < limits.tiny or ratio >= limits.max ** (1 / n))
        ):
            # Combine (a/R)^n with e^(n-2) when separate powers would
            # go out of range, as in zonal_potential.
            scaled = scale * ratio**2 * field._scaled_zonal(n // 2, ratio**2 * field.e2)
        else:
            # Preserve the multiplication order for exact cancellation
            # of coefficients already scaled in the model basis.
            scaled = scale * ratio**n * zonal
        yield harmonic_index(n, 0), -scaled / np.sqrt(2 * n + 1)


def _coefficients(field, gm, reference_radius, first, last, model=None):
    if not isinstance(field, LevelEllipsoid):
        raise TypeError("Expected a LevelEllipsoid")
    first, last = _band(first), _band(last)
    if first > last or (model is not None and last > model.degree):
        raise ValueError("Expected an ordered interval within the series")
    mass = _constant(gm, _GM)
    radius = _constant(reference_radius, u.m)
    if gm.to_base_units().units != _GM or reference_radius.to_base_units().units != u.m:
        raise ValueError("Expected a gravitational parameter and a length")

    if model is None:
        cosine = np.zeros(harmonic_size(last))
        sine = np.zeros_like(cosine)
    else:
        cosine = model.cosine.copy()
        sine = model.sine

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for index, value in _terms(field, mass, radius, first, last):
            if model is None:
                cosine[index] = value
            elif index == 0 and cosine[0] == 1:
                # Subtract the two GMs before the division rounds their ratio.
                cosine[0] = (mass - field.gm.magnitude) / mass
            else:
                cosine[index] -= value
    return Harmonics(cosine, sine)


def normal_zonals(degree, *, gm, reference_radius, field=GRS80, min_degree=0):
    r"""Express the normal gravitational field in a model's harmonic basis.

    Parameters
    ----------
    degree : int
        Highest represented degree, from 0 to 2190 inclusive.
    gm, reference_radius : pint.Quantity
        Positive scalar gravitational parameter and expansion radius of
        the target model, in units compatible with m³/s² and metres.
    field : LevelEllipsoid, default GRS80
        Normal field with the same centre and polar axis as the model.
    min_degree : int, default 0
        First degree to include, from zero through `degree`.

    Returns
    -------
    Harmonics
        Dimensionless fully normalised coefficients without Condon-Shortley
        phase. Only even cosine zonals in the interval can be nonzero.
        The centrifugal potential is excluded.

    Raises
    ------
    TypeError, ValueError
        For invalid degrees, field, units or model parameters.
    FloatingPointError
        If scaling overflows.

    Notes
    -----
    Let :math:`GM_U,a` describe the normal field and :math:`GM,R` the
    model. Equating the terms of their exterior expansions [1]_ and using
    :math:`\bar P_{n0}=\sqrt{2n+1}\,P_n` gives

    .. math::

       \bar C^U_{n0} = -\frac{GM_U}{GM}\left(\frac{a}{R}\right)^n
                        \frac{J_n}{\sqrt{2n+1}}.

    The convention of :meth:`LevelEllipsoid.zonal` gives :math:`J_0=-1`.
    Changing the expansion radius leaves the physical field unchanged.

    References
    ----------
    .. [1] Barthelmes, F. (2013). Definition of Functionals of the
       Geopotential and Their Calculation from Spherical Harmonic Models.
       GFZ STR 09/02, revised edition, equations 109-111.
       https://icgem.gfz.de/docs/str-0902-revised.pdf#page=22

    Examples
    --------
    >>> from thegeodesy.gravity import GRS80, normal_zonals
    >>> normal = normal_zonals(2, gm=2*GRS80.gm, reference_radius=GRS80.a)
    >>> float(normal.cosine[0])
    0.5
    """
    return _coefficients(field, gm, reference_radius, min_degree, degree)


def subtract_normal_zonals(
    coefficients, *, gm, reference_radius, field=GRS80, min_degree=0, max_degree=None
):
    r"""Subtract the normal gravitational coefficients in a degree interval.

    Parameters
    ----------
    coefficients : Harmonics
        Dimensionless fully normalised model through degree 2190, without
        Condon-Shortley phase. Use consistent axes and tide conventions.
    gm, reference_radius : pint.Quantity
        Positive scalar model GM and expansion radius in units compatible
        with m³/s² and metres.
    field : LevelEllipsoid, default GRS80
        Normal field to subtract using :func:`normal_zonals`.
    min_degree, max_degree : int, optional
        Inclusive interval within the model. Defaults to zero through the
        model degree. Set the lower limit above zero for a band without a
        monopole. Skip subtraction if the bands do not intersect.

    Returns
    -------
    Harmonics
        New series of the same degree. Only even cosine zonals within
        the interval change. Other terms pass through unchanged.

    Raises
    ------
    TypeError, ValueError
        For invalid coefficients, interval, field, units or model parameters.
    FloatingPointError
        If scaling or subtraction overflows.

    Notes
    -----
    With common rotation the centrifugal potentials cancel and the
    disturbing coefficients are model minus normal coefficients. For
    :math:`C_{00}=1`, compute :math:`(GM-GM_U)/GM` before rounding the
    ratio. An explicit zero at degree zero still receives the subtraction.

    Examples
    --------
    >>> from thegeodesy.gravity import GRS80, subtract_normal_zonals
    >>> from thegeodesy.numerics import Harmonics
    >>> result = subtract_normal_zonals(Harmonics([1], [0]),
    ...     gm=GRS80.gm, reference_radius=GRS80.a)
    >>> result.cosine.tolist()
    [0.0]
    """
    if not isinstance(coefficients, Harmonics):
        raise TypeError("Expected real harmonic coefficients")
    _band(coefficients.degree)
    if max_degree is None:
        max_degree = coefficients.degree
    return _coefficients(
        field, gm, reference_radius, min_degree, max_degree, coefficients
    )
