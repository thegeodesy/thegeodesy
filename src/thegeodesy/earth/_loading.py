"""Gravity response to a thin load on a spherical Earth."""

from typing import NamedTuple

import numpy as np
from scipy import sparse

from thegeodesy import u
from thegeodesy.gravity._harmonics import _constant
from thegeodesy.metrology import Quantity, propagate
from thegeodesy.metrology._quantity import _check_sources

from ._tides import _labelled, _response_factors


def _load_constant(name, value, unit):
    try:
        number = _constant(value, unit)
        # Pint permits conversions involving radians as a unit of one.
        # Neither density nor G can contain an extra angular factor.
        if u.Quantity(1, value.units).to_base_units().units != unit:
            raise ValueError("Unexpected angular factor")
        return number
    except TypeError as exc:
        raise TypeError(f"Supply {name} in the shared unit registry") from exc
    except ValueError as exc:
        raise ValueError(
            f"Supply {name} as a finite positive scalar in {unit} or equivalent units"
        ) from exc


class SurfaceLoadResponse(NamedTuple):
    """Downward gravity effects per unit load height, indexed by degree.

    Attributes
    ----------
    degree : numpy.ndarray
        Consecutive integer degrees starting at zero.
    frame : str
        Declared reference frame of the load Love numbers.
    direct : pint.Quantity
        Attraction of the sheet in m/s² per metre (s⁻²).
    elastic : pint.Quantity
        Change due to the induced potential and radial displacement in
        m/s² per metre (s⁻²). Both arrays have the shape of `degree`.
    """

    degree: np.ndarray
    frame: str
    direct: u.Quantity
    elastic: u.Quantity


def surface_load_response(h_prime, k_prime, *, frame, density, gravitational_constant):
    r"""Return the direct and elastic gravity effects of a surface load by degree.

    Parameters
    ----------
    h_prime, k_prime : array_like or pint.Quantity
        Load Love numbers for outward radial displacement and induced
        potential, respectively. Supply two non-empty, equal-length vectors
        of finite, unmasked real numbers. Supply plain numbers or a single
        dimensionless quantity per vector from the shared registry. Extract
        the quantity first if a labelled array wraps it. Boolean flags are
        invalid. Index :math:`n` gives degree :math:`n`, starting at zero.
    frame : str
        Non-empty frame name without surrounding whitespace, for example
        "CE" for the centre of mass of the solid Earth or "CM" for that of
        the entire Earth system. Supply both vectors in this frame.
    density : pint.Quantity
        Finite positive scalar load density in kg/m³ or equivalent units.
    gravitational_constant : pint.Quantity
        Finite positive scalar Newtonian constant G in m³/(kg s²) or
        equivalent units.

    Returns
    -------
    SurfaceLoadResponse
        Two downward-positive multipliers in s⁻² for each degree, with
        the input shape and frame. Multiply each by a signed load height
        coefficient of the same degree to obtain an acceleration. The
        caller chooses the sign of any correction.

    Raises
    ------
    TypeError, ValueError
        For missing or incompatible units, invalid frame, masked or
        non-finite values, invalid shapes or non-positive density or G.
        Neither constant may contain a residual angular factor.
    FloatingPointError
        If the calculation overflows or underflows.

    Notes
    -----
    For a thin sheet at radius :math:`a`, the degree :math:`n` potential
    per unit height is :math:`U_n=4\pi G\rho a/(2n+1)`. The symmetric
    surface convention averages the inward attractions just outside and
    inside the sheet, :math:`(n+1)U_n/a` and :math:`-nU_n/a`. The induced
    exterior potential contributes :math:`(n+1)k'_n U_n/a`. Moving outwards
    by :math:`h'_n U_n/g` in the background gravity gradient :math:`-2g/a`
    supplies the other elastic term. Thus the two parts of the response are

    .. math::

        D_n = \frac{2\pi G\rho}{2n+1}, \qquad
        E_n = D_n \left[2(n+1)k'_n-4h'_n\right].

    Their sum is the multiplier in Sulzbach et al. [1]_, using spherical
    gravity :math:`g=4\pi G a\bar{\rho}/3` for mean Earth density
    :math:`\bar{\rho}` and the supplied load density :math:`\rho`.
    Use the same harmonic normalisation for height and gravity. This
    linear response applies at the load radius and excludes local height
    effects.

    Degree zero uses the supplied uniform-load response unchanged. The
    caller controls the mean load. Degree one uses both numbers as
    supplied in the declared frame [2]_. The frame name records the
    convention. The caller ensures consistency of the two vectors.

    References
    ----------
    .. [1] Sulzbach, R. et al. (2022). Modeling gravimetric signatures of
       third-degree ocean tides and their detection in superconducting
       gravimeter records. Journal of Geodesy 96, 35, section 5, equation (8).
       https://doi.org/10.1007/s00190-022-01609-w
    .. [2] Blewitt, G. (2003). Self-consistency in reference frames, geocenter
       definition, and surface loading of the solid Earth. Journal of
       Geophysical Research 108(B2), 2103, equation (17) and Table 1.
       https://doi.org/10.1029/2002JB002082

    Examples
    --------
    Apply synthetic degree-one numbers to a positive 3 cm coefficient.

    >>> from thegeodesy import u
    >>> from thegeodesy.conventions import iers2010
    >>> from thegeodesy.earth import surface_load_response
    >>> response = surface_load_response(
    ...     [0, -0.25], [0, 0], frame="CE", density=1027 * u.kg / u.m**3,
    ...     gravitational_constant=iers2010.G,
    ... )
    >>> effect = (response.direct[1] + response.elastic[1]) * (3 * u.cm)
    >>> print(f"{effect.m_as(u.uGal):.6f} µGal")
    0.861360 µGal
    """
    if not isinstance(frame, str) or not frame or frame.strip() != frame:
        raise ValueError("Supply a reference frame for the load Love numbers")

    with np.errstate(all="raise"):
        h = _response_factors(h_prime)
        k = _response_factors(k_prime)
        if h.ndim != 1 or not h.size or h.shape != k.shape:
            raise ValueError(
                "Supply non-empty vectors h_prime and k_prime of equal length"
            )

        rho = _load_constant("density", density, u.kg / u.m**3)
        G = _load_constant(
            "gravitational_constant", gravitational_constant, u.m**3 / (u.kg * u.s**2)
        )

        degree = np.arange(h.size)
        direct = 2 * np.pi / (2 * degree + 1) * G * rho
        elastic = direct * (2 * (degree + 1) * k - 4 * h)

    return SurfaceLoadResponse(degree, frame, direct / u.s**2, elastic / u.s**2)


def _spectral_load(
    field,
    *,
    radius,
    mean_density,
    density,
    k_prime,
    frame,
    normalisation,
    degree_zero,
    degree_one,
    inverse,
    observed_degrees=None,
):
    from thegeodesy.numerics import Harmonics

    if not isinstance(field, Harmonics):
        raise TypeError("Supply canonical packed Harmonics")
    if not isinstance(normalisation, str) or normalisation != "4pi":
        raise ValueError(
            "Harmonics uses 4pi normalisation without Condon-Shortley phase"
        )
    if not isinstance(frame, str) or not frame or frame.strip() != frame:
        raise ValueError("Supply the reference frame of the load Love numbers")
    for policy in (degree_zero, degree_one):
        if not isinstance(policy, str) or policy not in ("include", "exclude"):
            raise ValueError("Declare each low-degree policy as include or exclude")
    k = _response_factors(k_prime)
    if k.ndim != 1 or k.size < field.degree + 1:
        raise ValueError("Load Love numbers do not cover the coefficient degree")
    a = _load_constant("radius", radius, u.m)
    rho = _load_constant("density", density, u.kg / u.m**3)
    mean = _load_constant("mean_density", mean_density, u.kg / u.m**3)
    c, s = np.empty_like(field.cosine), np.empty_like(field.sine)
    start = 0
    with np.errstate(all="raise"):
        factor = (
            (3 * (rho / mean) / a)
            * (1 + k[: field.degree + 1])
            / (2 * np.arange(field.degree + 1) + 1)
        )
        for n, f in enumerate(factor):
            end = start + n + 1
            excluded = (n == 0 and degree_zero == "exclude") or (
                n == 1 and degree_one == "exclude"
            )
            if excluded or (observed_degrees is not None and not observed_degrees[n]):
                if np.any(field.cosine[start:end]) or np.any(field.sine[start:end]):
                    raise ValueError("Excluded degree must have zero coefficients")
                c[start:end] = s[start:end] = 0.0
            elif inverse:
                if f == 0:
                    raise ValueError(f"Noninvertible load response at degree {n}")
                c[start:end] = field.cosine[start:end] / f
                s[start:end] = field.sine[start:end] / f
            else:
                c[start:end] = field.cosine[start:end] * f
                s[start:end] = field.sine[start:end] * f
            start = end
    return Harmonics(c, s)


def surface_load_coefficients(
    height,
    *,
    radius,
    mean_density,
    density,
    k_prime,
    frame,
    normalisation,
    degree_zero,
    degree_one,
):
    r"""Map matched-sphere load height coefficients to potential coefficients.

    Parameters
    ----------
    height : Harmonics
        Real fully normalised height coefficients, numerical metres.
    radius : pint.Quantity
        Positive matched load and gravity expansion radius.
    mean_density, density : pint.Quantity
        Positive mean body and load densities in mass per volume.
    k_prime : array_like or pint.Quantity
        Finite dimensionless potential load Love numbers indexed by degree,
        covering every represented degree.
    frame : str
        Declared frame of the supplied load Love numbers.
    normalisation : {'4pi'}
        Explicit matching normalisation without Condon-Shortley phase.
    degree_zero, degree_one : {'include', 'exclude'}
        Explicit separate policies. An excluded represented degree must
        have zero coefficients. Included degrees use supplied numbers.

    Returns
    -------
    Harmonics
        Dimensionless exterior potential coefficients in GM/r convention.

    Raises
    ------
    TypeError, ValueError
        For invalid units, conventions, low-degree policies, nonzero excluded
        degrees or insufficient coverage of the load Love numbers.
    FloatingPointError
        If the calculation overflows or underflows.

    Notes
    -----
    A thin spherical sheet has potential coefficient per height
    :math:`4\pi G\rho a/(2n+1)` on the surface. Divide by GM/a and
    multiply by :math:`1+k'_n`, where GM = 4 pi G mean_density a³/3.
    Unlike :func:`surface_load_response`, this is a potential coefficient,
    not an acceleration at the sheet and not a displacement correction.
    No reference-frame transformation, density selection or low-degree
    restoration is performed. An exactly zero response maps to zero
    but is not invertible.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> p = surface_load_coefficients(Harmonics([2], [0]), radius=2*u.m,
    ...     mean_density=3*u.kg/u.m**3, density=1*u.kg/u.m**3, k_prime=[0],
    ...     frame="test", normalisation="4pi", degree_zero="include",
    ...     degree_one="exclude")
    >>> p.cosine.tolist()
    [1.0]
    """
    return _spectral_load(
        height,
        radius=radius,
        mean_density=mean_density,
        density=density,
        k_prime=k_prime,
        frame=frame,
        normalisation=normalisation,
        degree_zero=degree_zero,
        degree_one=degree_one,
        inverse=False,
    )


def inverse_surface_load_coefficients(
    coefficients,
    *,
    radius,
    mean_density,
    density,
    k_prime,
    frame,
    normalisation,
    degree_zero,
    degree_one,
):
    r"""Recover matched-sphere load height in metres from potential coefficients.

    Parameters
    ----------
    coefficients : Harmonics
        Dimensionless exterior potential coefficients in GM/r convention.
    radius : pint.Quantity
        Positive matched load and gravity expansion radius.
    mean_density, density : pint.Quantity
        Positive mean body and load densities in mass per volume.
    k_prime : array_like or pint.Quantity
        Finite dimensionless potential load Love numbers indexed by degree,
        covering every represented degree.
    frame : str
        Declared frame of the supplied load Love numbers.
    normalisation : {'4pi'}
        Explicit matching normalisation without Condon-Shortley phase.
    degree_zero, degree_one : {'include', 'exclude'}
        Separate policies. Each excluded degree must have zero coefficients.

    Returns
    -------
    Harmonics
        Real fully normalised load height coefficients in numerical metres.

    Raises
    ------
    TypeError, ValueError
        For invalid parameters as in `surface_load_coefficients` or a zero
        response at an included degree, even for a zero coefficient.
    FloatingPointError
        If the calculation overflows or underflows.

    Notes
    -----
    Invert :func:`surface_load_coefficients` by multiplying each included
    degree by :math:`a\bar{\rho}(2n+1)/[3\rho(1+k'_n)]`, where
    :math:`a` is the radius and :math:`\bar{\rho}` and :math:`\rho`
    are the mean body and load densities.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics
    >>> h = inverse_surface_load_coefficients(Harmonics([1], [0]), radius=2*u.m,
    ...     mean_density=3*u.kg/u.m**3, density=1*u.kg/u.m**3, k_prime=[0],
    ...     frame="test", normalisation="4pi", degree_zero="include",
    ...     degree_one="exclude")
    >>> h.cosine.tolist()
    [2.0]
    """
    return _spectral_load(
        coefficients,
        radius=radius,
        mean_density=mean_density,
        density=density,
        k_prime=k_prime,
        frame=frame,
        normalisation=normalisation,
        degree_zero=degree_zero,
        degree_one=degree_one,
        inverse=True,
    )


class LoadCoefficientResponses(NamedTuple):
    """Packed coefficient measurements and the retained observed-degree mask."""

    cosine: Quantity
    sine: Quantity
    observed_degrees: np.ndarray


def _measurement(value, unit):
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity):
        raise TypeError("Supply coefficient measurements with units")
    if u.Quantity(1, value.nominal.units).to_base_units().units != unit:
        raise ValueError(f"Supply coefficients in {unit} without angular factors")
    return value.to(unit)


def surface_load_coefficient_responses(
    cosine,
    sine,
    *,
    radius,
    mean_density,
    density,
    k_prime,
    frame,
    normalisation,
    degree_zero,
    degree_one,
    observed_degrees,
    inverse=False,
):
    r"""Propagate signed first-order matched-sphere load coefficient responses.

    Parameters
    ----------
    cosine, sine : Quantity or pint.Quantity
        Packed degree-major coefficients, in length units for forward
        conversion or dimensionless for inverse conversion. Zonal sine
        entries, including their responses, must vanish.
    radius, mean_density, density : Quantity or pint.Quantity
        Positive scalar measurements in length and density units.
    k_prime : Quantity, pint.Quantity or array_like
        Dimensionless potential load Love numbers, one per degree.
    frame, normalisation, degree_zero, degree_one
        Conventions and low-degree policies as in surface_load_coefficients.
    observed_degrees : array_like of bool
        One flag per represented degree. False means unobserved, not a
        measured zero. Unobserved or excluded coefficients must have
        zero placeholders and no coefficient responses. The returned
        mask excludes these degrees.
    inverse : bool, optional
        Recover load heights instead of dimensionless potential coefficients.

    Returns
    -------
    LoadCoefficientResponses
        Packed cosine and sine measurements with shared source identities.
        Forward results are dimensionless and inverse results are in metres.
        The read-only mask distinguishes missing degrees from measured zeros.

    Raises
    ------
    TypeError, ValueError
        For inconsistent units, source definitions, packed shapes or
        conventions, invalid placeholders, missing response factors or
        a singular inverse on an observed degree.

    Notes
    -----
    For F=3 rho (1+k)/(a mean_density (2n+1)), forward y=F x,
    inverse y=x/F. Differentiate each expression with respect to x,
    the corresponding k, the shared radius and both densities.
    A zero forward response may still have nonzero k sensitivity;
    a zero included inverse response is undefined even at x=0.
    No covariance is inferred for unobserved degrees. Linearisation
    does not validate large uncertainties near singularity.

    Examples
    --------
    >>> r = surface_load_coefficient_responses([2]*u.m, [0]*u.m,
    ...     radius=2*u.m, mean_density=3*u.kg/u.m**3, density=1*u.kg/u.m**3,
    ...     k_prime=[0], frame="test", normalisation="4pi",
    ...     degree_zero="include", degree_one="exclude", observed_degrees=[True])
    >>> r.cosine.nominal.magnitude.tolist()
    [1.0]
    """
    from thegeodesy.numerics import Harmonics

    if type(inverse) is not bool:
        raise TypeError("Specify a boolean inverse flag")
    in_unit, out_unit = (u.dimensionless, u.m) if inverse else (u.m, u.dimensionless)
    c, s = _measurement(cosine, in_unit), _measurement(sine, in_unit)
    _check_sources((c, s))
    field = Harmonics(c.nominal.magnitude, s.nominal.magnitude)
    if _labelled(observed_degrees):
        raise TypeError("Supply plain observed-degree flags without units")
    flags = np.asarray(observed_degrees)
    if (
        np.ma.is_masked(observed_degrees)
        or flags.dtype.kind != "b"
        or flags.shape != (field.degree + 1,)
    ):
        raise ValueError("Supply one observed-degree boolean per degree")
    flags = flags.copy()
    if degree_zero == "exclude":
        flags[0] = False
    if field.degree and degree_one == "exclude":
        flags[1] = False
    if isinstance(k_prime, Quantity):
        _response_factors(k_prime.nominal)
        k = k_prime.to(u.dimensionless)
    else:
        k = Quantity.exact(_response_factors(k_prime) * u.dimensionless)
    density_unit = u.kg / u.m**3
    quantities = []
    for name, value, unit in (
        ("radius", radius, u.m),
        ("mean_density", mean_density, density_unit),
        ("density", density, density_unit),
    ):
        q = value if isinstance(value, Quantity) else Quantity.exact(value)
        _load_constant(name, q.nominal, unit)
        quantities.append(q.to(unit))
    a, mean, rho = quantities
    result = _spectral_load(
        field,
        radius=a.nominal,
        mean_density=mean.nominal,
        density=rho.nominal,
        k_prime=k.nominal,
        frame=frame,
        normalisation=normalisation,
        degree_zero=degree_zero,
        degree_one=degree_one,
        inverse=inverse,
        observed_degrees=flags,
    )
    degree = np.repeat(np.arange(field.degree + 1), np.arange(1, field.degree + 2))
    active = flags[degree]
    zonal = np.arange(field.degree + 1)
    zonal = zonal * (zonal + 1) // 2
    # Validate unknown placeholders and zonal sine source rows.
    blocked_sine = ~active
    blocked_sine[zonal] = True
    for q, blocked in ((c, ~active), (s, blocked_sine)):
        if any(matrix[blocked].count_nonzero() for matrix in q.responses.values()):
            raise ValueError(
                "Unobserved, excluded or zonal sine coefficients must have no responses"
            )
    # Match the nominal scaling order, avoiding a product of radius and density.
    scale = 3 * (rho.nominal.magnitude / mean.nominal.magnitude) / a.nominal.magnitude
    base = scale / (2 * degree + 1)
    love = k.nominal.magnitude[degree]
    f = scale * (1 + love) / (2 * degree + 1)
    factor = np.zeros_like(f)
    if inverse:
        factor[active] = 1 / f[active]
    else:
        factor[active] = f[active]
    direction = -1 if inverse else 1

    def channel(q, nominal):
        dk = np.zeros_like(f)
        if inverse:
            dk[active] = -nominal[active] / (1 + love[active])
        else:
            dk[active] = q.nominal.magnitude[active] * base[active]
        jac = sparse.csr_matrix(
            (dk, (np.arange(degree.size), degree)), shape=(degree.size, k.nominal.size)
        )
        return propagate(
            nominal * out_unit,
            (q, sparse.diags(factor, format="csr")),
            (k, jac),
            (a, (-direction * nominal / a.nominal.magnitude)[:, None]),
            (mean, (-direction * nominal / mean.nominal.magnitude)[:, None]),
            (rho, (direction * nominal / rho.nominal.magnitude)[:, None]),
        )

    flags.flags.writeable = False
    return LoadCoefficientResponses(
        channel(c, result.cosine), channel(s, result.sine), flags
    )
