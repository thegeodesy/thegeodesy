"""Subinterval integrals in the ordinary Legendre basis."""

from numbers import Integral

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_legendre

from ._coefficients import _degree, _real
from ._legendre import legendre


def _scalar(value, name):
    data = _real(value)
    if data.ndim:
        raise ValueError(f"Expected a scalar {name}")
    return float(data)


def _bounds(interval, coordinate):
    bounds = _real(interval)
    if bounds.shape != (2,) or bounds[0] > bounds[1]:
        raise ValueError("Expected an ordered pair of interval bounds")
    if not callable(coordinate):
        if coordinate not in ("x", "1+x", "1-x"):
            raise ValueError("Expected coordinate 'x', '1+x' or '1-x'")
        lower, upper = (-1, 1) if coordinate == "x" else (0, 2)
        if bounds[0] < lower or bounds[1] > upper:
            raise ValueError(f"Expected interval in [{lower}, {upper}]")
    return bounds


def _basis(degree, t, coordinate):
    if callable(coordinate):
        return legendre(degree, _scalar(coordinate(t), "Legendre argument"))
    if coordinate == "x":
        return legendre(degree, t)

    # Retain high-degree changes even if 1-t rounds to unity. In DLMF
    # 14.3.1 the omitted series starts below (1e-5)^3 / 288 < 4e-18.
    t = np.asarray(t)
    p = legendre(degree, 1 - t)
    close = degree * (degree + 1) * t < 1e-5
    if np.any(close):
        j = np.arange(degree + 1, dtype=float)[:, None]
        scale = j * (j + 1)
        d = t[close]
        p[:, close] = 1 - (scale / 2) * d * (1 - (scale - 2) / 8 * d)
    if coordinate == "1+x":
        p[1::2] *= -1
    return p


def _adaptive(
    function, bounds, shape, *, epsabs=1e-11, epsrel=1e-11, limit=10000, points=None
):
    epsabs, epsrel = _scalar(epsabs, "epsabs"), _scalar(epsrel, "epsrel")
    if min(epsabs, epsrel) < 0 or max(epsabs, epsrel) == 0:
        raise ValueError("Expected non-negative tolerances with at least one positive")
    if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 1:
        raise ValueError("Expected a positive integer subdivision limit")
    if points is not None:
        points = _real(points)
        if points.ndim != 1:
            raise ValueError("Expected a vector of breakpoints")
    if bounds[0] == bounds[1]:
        return np.zeros(shape)

    result, error, info = quad_vec(
        function,
        *bounds,
        epsabs=epsabs,
        epsrel=epsrel,
        norm="max",
        limit=int(limit),
        points=points,
        full_output=True,
    )
    if not info.success:
        raise ArithmeticError(info.message)
    if not np.isfinite(error) or not np.all(np.isfinite(result)):
        raise ArithmeticError("Non-finite quadrature result or error estimate")
    return result


def legendre_moments(
    degree,
    integrand,
    *,
    interval=(-1, 1),
    coordinate="x",
    epsabs=1e-11,
    epsrel=1e-11,
    limit=10000,
    points=None,
):
    r"""Integrate a supplied function against ordinary Legendre polynomials.

    Parameters
    ----------
    degree : int
        Highest degree, non-negative.
    integrand : callable
        Function of the scalar integration variable t. Return a finite real
        magnitude including any change-of-variable factor.
    interval : pair of float, optional
        Increasing or equal bounds (a, b) in t, default (-1, 1).
    coordinate : {'x', '1+x', '1-x'} or callable, optional
        Use t = x (default) in [-1, 1] or an endpoint distance t = 1+x
        or t = 1-x in [0, 2]. Alternatively supply a scalar function
        mapping t to x in [-1, 1], for example cosine for t in radians.
    epsabs, epsrel : float, optional
        Absolute and relative tolerances for the maximum norm of the
        moment vector. Both default to 1e-11. Supply non-negative values
        with at least one positive.
    limit : int, optional
        Positive subdivision limit for adaptive quadrature, default 10000.
    points : array_like, optional
        One-dimensional sequence of breakpoints in t. Default is None.

    Returns
    -------
    numpy.ndarray
        Moments of degrees 0 through degree, shape (degree+1,), in the
        units of the integrand times those of t. Equal bounds give zeros.

    Raises
    ------
    TypeError, ValueError
        For invalid arguments, callback values or quadrature options.
    ArithmeticError
        If adaptive quadrature fails to converge or gives non-finite results.

    Notes
    -----
    With :math:`P_n(1)=1` and :math:`f` the supplied integrand, compute

    .. math::

        M_n = \int_a^b f(t) P_n(x(t))\,dt.

    For an integral with respect to increasing x, include
    :math:`|dx/dt|` in f for a monotone change of variable. For example,
    :math:`x=\cos t` on :math:`[0,\pi]` requires a factor :math:`\sin t`.
    A distance from an endpoint can remain small and non-zero even when
    x rounds to that endpoint. Evaluate sensitive factors directly in t.
    The basis uses the degree recurrence of Dunster (2026) [1]_.
    For tiny endpoint distances it uses the quadratic expansion about
    unity [1]_ with parity at the negative endpoint.
    SciPy's adaptive quadrature estimates a single error for the vector.
    Small components may need a tighter absolute tolerance.

    References
    ----------
    .. [1] Dunster, T. M. (2026). Legendre and Related Functions.
       NIST Digital Library of Mathematical Functions, 1.2.9,
       Eqs. 14.10.3 and 14.3.1 at order zero. https://dlmf.nist.gov/14

    Examples
    --------
    >>> import numpy as np
    >>> from thegeodesy.numerics import legendre_moments
    >>> legendre_moments(2, lambda x: x**2).round(6).tolist()
    [0.666667, 0.0, 0.266667]
    >>> cap = legendre_moments(1, np.sin, interval=(0, 1e-8), coordinate=np.cos)
    >>> bool(np.allclose(cap, [5e-17, 5e-17], atol=0, rtol=1e-14))
    True
    """
    degree = _degree(degree)
    if not callable(integrand):
        raise TypeError("Expected a callable integrand")
    bounds = _bounds(interval, coordinate)

    def moments(t):
        p = _basis(degree, t, coordinate)
        return _scalar(integrand(t), "integrand value") * p

    return _adaptive(
        moments,
        bounds,
        (degree + 1,),
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
        points=points,
    )


def _gauss(n, k, bounds, coordinate):
    """Choose enough shared nodes for every product up to degree n+k."""
    nodes, weights = roots_legendre((n + k) // 2 + 1)
    width = bounds[1] - bounds[0]
    t = bounds[0] + width * ((nodes + 1) / 2)
    p = _basis(max(n, k), t, coordinate)
    return ((p[: n + 1] * (weights / 2)) @ p[: k + 1].T) * width


def _recurrence(n, k, bounds, coordinate):
    """Use a single extra row to supply the last diagonal recurrence."""
    if n < k:
        return _recurrence(k, n, bounds, coordinate).T

    p = _basis(n + 1, bounds, coordinate)
    # P'_(j+1) - P'_(j-1) = (2j+1) P_j. Retain the small factor in
    # (1-x)(1+x) even when converting a distance to x rounds it to +/-1.
    j = np.arange(n + 2)
    derivative = np.zeros_like(p)
    derivative[1:] = (2 * j[:-1, None] + 1) * p[:-1]
    for start in (1, 2):
        derivative[start::2] = derivative[start::2].cumsum(axis=0)
    factor = (1 - bounds) * (1 + bounds) if coordinate == "x" else bounds * (2 - bounds)
    flux = derivative * factor

    def boundary(i):
        return np.outer(p[:, i], flux[: k + 1, i]) - np.outer(flux[:, i], p[: k + 1, i])

    # Increasing 1-x traverses the x interval backwards.
    lower, upper = (1, 0) if coordinate == "1-x" else (0, 1)
    result = boundary(upper) - boundary(lower)
    eigenvalues = j * (j + 1)
    difference = eigenvalues[:, None] - eigenvalues[: k + 1]
    np.fill_diagonal(difference, 1)
    result /= difference

    result[0, 0] = bounds[1] - bounds[0]
    for i in range(1, k + 1):
        diagonal = (
            (2 * i - 1)
            * (result[i - 1, i - 1] + (i + 1) / i * result[i + 1, i - 1])
            / (2 * i + 1)
        )
        if i > 1:
            diagonal -= (i - 1) / i * result[i, i - 2]
        result[i, i] = diagonal
    return result[:-1]


def legendre_product_integrals(
    degree,
    other_degree=None,
    *,
    interval=(-1, 1),
    coordinate="x",
    method="recurrence",
    **options,
):
    r"""Integrate a rectangular array of ordinary Legendre polynomial products.

    Parameters
    ----------
    degree, other_degree : int
        Non-negative maximum degrees along rows and columns. The column
        maximum defaults to the row maximum.
    interval : pair of float, optional
        Increasing or equal dimensionless bounds (a, b) in the selected
        coordinate t, default (-1, 1).
    coordinate : {'x', '1+x', '1-x'}, optional
        Use t = x (default) in [-1, 1] or an endpoint distance t = 1+x
        or t = 1-x in [0, 2]. The measure is positive in all cases.
    method : {'recurrence', 'gauss', 'adaptive'}, optional
        Use a boundary recurrence (default), Gauss-Legendre quadrature
        or checked adaptive quadrature.
    **options
        For 'adaptive' only, supply 'epsabs', 'epsrel', 'limit' or
        'points' as in :func:`legendre_moments`. The error norm is
        the largest absolute entry across the whole array.

    Returns
    -------
    numpy.ndarray
        Dimensionless integrals for all degrees starting at zero,
        shape (degree+1, other_degree+1). Equal bounds give zeros.

    Raises
    ------
    TypeError, ValueError
        For invalid degrees, bounds, method or quadrature options.
    ArithmeticError
        If adaptive quadrature fails to converge or gives non-finite results.

    Notes
    -----
    For :math:`P_n(1)=1`, compute
    :math:`I_{nk}=\int_a^b P_n(x(t)) P_k(x(t))\,dt`.
    Subtracting the two Legendre equations [1]_ gives, for unequal degrees,

    .. math::

        I_{nk} = \frac{[P_n F_k - F_n P_k]_{x_\min}^{x_\max}}
                      {n(n+1)-k(k+1)}, \qquad F_n=(1-x^2)P'_n.

    For the diagonal, expand :math:`xP_iP_{i-1}` by applying the degree
    recurrence [1]_ to each factor in turn. Equating the two integrals
    gives :math:`I_{ii}` from :math:`I_{i-1,i-1}`, :math:`I_{i+1,i-1}`
    and, for :math:`i>1`, :math:`I_{i,i-2}`. Start with :math:`I_{00}=b-a`.

    Below width 1e-4 the default switches to Gauss-Legendre quadrature
    to avoid cancellation in the boundary difference. A rule with
    :math:`\lfloor (n+k)/2 \rfloor+1` nodes integrates products through
    degree :math:`n+k` exactly apart from rounding [2]_. For a very short
    interval at either endpoint, supply its width in the distance
    coordinate before subtracting from unity. As in :func:`legendre_moments`,
    this also preserves the leading variation of the basis near the endpoint.

    References
    ----------
    .. [1] Dunster, T. M. (2026). Legendre and Related Functions.
       NIST Digital Library of Mathematical Functions, 1.2.9,
       Eqs. 14.2.1, 14.3.1, 14.10.3 and 14.10.5. https://dlmf.nist.gov/14
    .. [2] Temme, N. M. (2026). Numerical Methods. NIST Digital Library of
       Mathematical Functions, 1.2.9, Sec. 3.5(v). https://dlmf.nist.gov/3.5

    Examples
    --------
    >>> from thegeodesy.numerics import legendre_product_integrals
    >>> legendre_product_integrals(2, 1, interval=(-1, 0.5)).tolist()
    [[1.5, -0.375], [-0.375, 0.375], [-0.1875, -0.1640625]]
    """
    n = _degree(degree)
    k = n if other_degree is None else _degree(other_degree)
    if callable(coordinate):
        raise TypeError("Product integrals require a linear coordinate")
    bounds = _bounds(interval, coordinate)
    shape = (n + 1, k + 1)
    if method == "adaptive":

        def products(t):
            p = _basis(max(n, k), t, coordinate)
            return np.outer(p[: n + 1], p[: k + 1])

        return _adaptive(products, bounds, shape, **options)

    if method not in ("recurrence", "gauss"):
        raise ValueError("Expected method 'recurrence', 'gauss' or 'adaptive'")
    if options:
        raise ValueError("Quadrature options require method='adaptive'")

    width = bounds[1] - bounds[0]
    if width == 0:
        return np.zeros(shape)
    if method == "gauss" or width < 1e-4:
        return _gauss(n, k, bounds, coordinate)
    return _recurrence(n, k, bounds, coordinate)
