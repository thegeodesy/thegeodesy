"""Real cosine and sine series ordered by degree, then order."""

from dataclasses import dataclass
from math import isqrt
from numbers import Integral

import numpy as np


def _degree(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("Expected an integer degree or order")
    if value < 0:
        raise ValueError("Degree and order must be non-negative")
    return int(value)


def harmonic_size(degree: int) -> int:
    """Return the number of triangular entries through degree n, including zero."""
    n = _degree(degree)
    return (n + 1) * (n + 2) // 2


def harmonic_index(degree: int, order: int) -> int:
    """Return the packed index n(n+1)/2 + m for integers 0 <= m <= n."""
    n, m = _degree(degree), _degree(order)
    if m > n:
        raise ValueError("Order exceeds degree")
    return n * (n + 1) // 2 + m


def _check_input(values):
    if hasattr(values, "units") or hasattr(values, "unit") or np.ma.is_masked(values):
        raise TypeError("Supply unmasked numerical magnitudes")
    if isinstance(values, list | tuple):
        for part in values:
            _check_input(part)


def _real(values):
    _check_input(values)
    data = np.asarray(values)
    if data.dtype.kind not in "fiu":
        raise TypeError("Expected real numerical values")
    data = np.asarray(data, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("Expected finite values")
    return data


def _normalisation_scale(n, normalisation):
    factor = np.ones(n + 1)
    if normalisation == "schmidt":
        factor /= np.sqrt(2 * np.arange(n + 1) + 1)
    elif normalisation == "orthonormal":
        factor /= np.sqrt(4 * np.pi)
    elif normalisation != "4pi":
        raise ValueError("Unknown harmonic normalisation")
    return factor


def _phase(n, csphase):
    if not isinstance(csphase, bool):
        raise TypeError("csphase must be a bool")
    return np.where(np.arange(n + 1) % 2, -1.0, 1.0) if csphase else np.ones(n + 1)


def _scale(n, normalisation, csphase):
    phase = _phase(n, csphase)
    factor = _normalisation_scale(n, normalisation)[:, None]
    return factor * phase if csphase else factor


def _unnormalised(normalisation):
    if not isinstance(normalisation, str):
        raise TypeError("Expected a harmonic normalisation name")
    return normalisation == "unnormalised"


def _binary_exponent(values, shape):
    _check_input(values)
    data = np.asarray(values)
    if data.shape != shape:
        raise ValueError("Exponents must match the packed coefficients")
    if data.dtype.kind not in "iu":
        raise TypeError("Expected integer binary exponents")
    # Leave headroom for the coefficient and scale exponents in int64.
    bounds = np.iinfo(np.int32)
    if int(data.min()) < bounds.min or int(data.max()) > bounds.max:
        raise ValueError("Binary exponents must fit signed 32-bit integers")
    return data


def _unnormalised_scale(n):
    """Binary mantissas and exponents of the 4pi basis scale N_nm."""
    mantissa = np.empty(n + 1)
    exponent = np.empty(n + 1, dtype=np.int64)
    mantissa[0], exponent[0] = np.frexp(np.sqrt(2 * n + 1))
    if n:
        m = np.arange(1, n + 1, dtype=np.float64)
        ratios = 1 / np.sqrt((n - m + 1) * (n + m))
        ratios[0] *= np.sqrt(2)
        rm, re = np.frexp(ratios)
        # Products of <=256 mantissas in [1/2,1) are normal. Carry
        # the normalised product and exponent into the next strip.
        for first in range(0, n, 256):
            part = slice(first, min(first + 256, n))
            out = slice(first + 1, part.stop + 1)
            mm, ee = np.frexp(mantissa[first] * np.cumprod(rm[part]))
            mantissa[out] = mm
            exponent[out] = exponent[first] + np.cumsum(re[part], dtype=np.int64) + ee
    return mantissa, exponent


def _unnormalised_row(values, scale, exponent, phase, *, inverse, degree, powers=None):
    # Basis is P_nm times N_nm; canonical coefficients equal raw / N_nm.
    m, e = np.frexp(values)
    if powers is not None:
        e = e + powers.astype(np.int64, copy=False)
    try:
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            if inverse:
                result = np.ldexp(m * scale * phase, e + exponent)
            else:
                result = np.ldexp(m / scale * phase, e - exponent)
    except FloatingPointError as exc:
        raise FloatingPointError(
            f"Coefficient conversion overflows at degree {degree}"
        ) from exc
    if np.any((values != 0) & (result == 0)):
        raise FloatingPointError(f"Nonzero coefficient underflows at degree {degree}")
    return result


def _convert_packed(cosine, sine, normalisation, csphase, *, inverse, exponents=None):
    raw = _unnormalised(normalisation)
    # Diagnose range loss when narrowing wider input before scaling.
    with np.errstate(over="raise", under="raise"):
        c, s = _real(cosine), _real(sine)
    if c.ndim != 1 or c.shape != s.shape or not c.size:
        raise ValueError("Expected two matching non-empty vectors")
    degree = (isqrt(8 * c.size + 1) - 3) // 2
    if harmonic_size(degree) != c.size:
        raise ValueError("Incomplete triangular layout")
    n = np.arange(degree + 1)
    if s[n * (n + 1) // 2].any():
        raise ValueError("Order-zero sine coefficients must vanish")
    phase = _phase(degree, csphase)
    factors = None if raw else _normalisation_scale(degree, normalisation)
    powers = (None, None)
    if exponents is not None:
        if not raw or inverse:
            raise ValueError("Binary exponents require unnormalised input")
        if not isinstance(exponents, (tuple, list)) or len(exponents) != 2:
            raise ValueError("Supply cosine and sine exponent vectors")
        powers = tuple(_binary_exponent(v, c.shape) for v in exponents)
    result = np.empty_like(c), np.empty_like(s)
    start = 0
    with np.errstate(over="raise", under="ignore"):
        for n in range(degree + 1):
            stop = start + n + 1
            if factors is None:
                scale, exponent = _unnormalised_scale(n)
            else:
                scale = factors[n] * phase[: n + 1]
            for vector, out, power in zip((c, s), result, powers, strict=True):
                if factors is None:
                    out[start:stop] = _unnormalised_row(
                        vector[start:stop],
                        scale,
                        exponent,
                        phase[: n + 1],
                        inverse=inverse,
                        degree=n,
                        powers=None if power is None else power[start:stop],
                    )
                elif inverse:
                    np.divide(vector[start:stop], scale, out=out[start:stop])
                else:
                    np.multiply(vector[start:stop], scale, out=out[start:stop])
            start = stop

    # Each diagonal factor is nonzero. Keep rounded subnormals, but
    # report loss of an entire coefficient without a full-size mask.
    # Raw conversion already checks each row. Other inverse factors
    # have magnitude at least one, so only forward scaling can lose terms.
    if not inverse and normalisation in ("schmidt", "orthonormal"):
        for before, after in zip((c, s), result, strict=True):
            if np.count_nonzero(before) != np.count_nonzero(after):
                raise FloatingPointError("Nonzero coefficient underflows")
    return result


@dataclass(frozen=True, eq=False)
class Harmonics:
    r"""Store a real field in a fully normalised basis without Condon-Shortley phase.

    Parameters
    ----------
    cosine, sine : array_like
        Finite numerical magnitudes in matching units. Each packed vector has
        length (L+1)(L+2)/2 through maximum degree L, in increasing degree n
        then order m. Supply every entry including C00 and zero S(n,0).

    Raises
    ------
    FloatingPointError
        If casting wider input to binary64 overflows or underflows.

    Notes
    -----
    Each term is :math:`\bar P_{nm}(\sin\phi)(C_{nm}\cos m\lambda+
    S_{nm}\sin m\lambda)` for geocentric latitude and east longitude.
    The real basis functions have squared integral :math:`4\pi` over
    the sphere. See Wieczorek & Meschede (2018), doi:10.1029/2018GC007529,
    and https://shtools.github.io/SHTOOLS/real-spherical-harmonics.html.
    The coefficient inner product is the ordinary sum over both vectors,
    with no extra factor for positive orders. Inputs are copied to float64.

    Examples
    --------
    >>> from thegeodesy.numerics import Harmonics, harmonic_index
    >>> field = Harmonics([1, 0, 2], [0, 0, -4])
    >>> float(field.sine[harmonic_index(1, 1)])
    -4.0
    """

    cosine: np.ndarray
    sine: np.ndarray

    def __post_init__(self):
        with np.errstate(over="raise", under="raise"):
            c, s = _real(self.cosine), _real(self.sine)
        if c.ndim != 1 or c.shape != s.shape or not c.size:
            raise ValueError("Expected two matching non-empty vectors")
        if harmonic_size(self.degree) != c.size:
            raise ValueError("Incomplete triangular layout")
        n = np.arange(self.degree + 1)
        if s[n * (n + 1) // 2].any():
            raise ValueError("Order-zero sine coefficients must vanish")
        for name, values in (("cosine", c), ("sine", s)):
            data = values.copy()
            data.flags.writeable = False
            object.__setattr__(self, name, data)

    @property
    def degree(self) -> int:
        """Highest represented degree, including any trailing zeros."""
        return (isqrt(8 * len(self.cosine) + 1) - 3) // 2

    @classmethod
    def from_packed(
        cls, cosine, sine, *, normalisation="4pi", csphase=False, exponents=None
    ):
        """Convert packed cosine and sine vectors to the canonical basis.

        Parameters
        ----------
        cosine, sine : array_like
            Matching triangular vectors in degree-major order, including
            zero order sine entries. Nonzero zonal sine is invalid.
        normalisation : {'4pi', 'schmidt', 'orthonormal', 'unnormalised'}, optional
            Input basis, as for :meth:`from_arrays`.
        csphase : bool, optional
            Remove the input phase when True.
        exponents : pair of array_like, optional
            For unnormalised input only. Supply matching packed integer
            vectors for cosine and sine, each in the signed 32-bit range.
            A mantissa x and exponent e denote x times 2**e. By default
            all exponents are zero. Supply binary64 mantissas and separate
            exponents when raw coefficients would underflow.

        Returns
        -------
        Harmonics
            Canonical coefficients. Conversion uses degree rows without
            square tables. The constructor copies the two converted
            packed vectors into read-only storage.

        Raises
        ------
        FloatingPointError
            If casting wider input to binary64 overflows or underflows,
            or if basis conversion overflows or rounds a nonzero coefficient
            to zero. Nonzero subnormal results can have reduced precision.

        Examples
        --------
        >>> Harmonics.from_packed([1,0,2], [0,0,-4], csphase=True).cosine.tolist()
        [1.0, 0.0, -2.0]
        >>> model = Harmonics.from_packed([0.5], [0], normalisation="unnormalised",
        ...                              exponents=([1], [0]))
        >>> model.cosine.tolist()
        [1.0]
        """
        return cls(
            *_convert_packed(
                cosine, sine, normalisation, csphase, inverse=False, exponents=exponents
            )
        )

    def packed(self, *, normalisation="4pi", csphase=False):
        """Return copies of the two packed vectors in the requested basis.

        Parameters
        ----------
        normalisation : {'4pi', 'schmidt', 'orthonormal', 'unnormalised'}, optional
            Output basis. Schmidt and orthonormal output coefficients
            multiply the canonical values by sqrt(2n+1) and sqrt(4 pi),
            respectively. Unnormalised output multiplies by the 4pi
            basis scale N_nm, combining binary mantissas and exponents
            before rounding. Nonzero values rounding to zero or overflowing
            raise FloatingPointError.
        csphase : bool, optional
            If True, reverse the sign of each odd order.

        Returns
        -------
        cosine, sine : numpy.ndarray
            Two independent vectors in degree-major order, each with
            (L+1)(L+2)/2 entries through degree L. Conversion uses no
            square tables and leaves the object unchanged.

        Examples
        --------
        >>> model = Harmonics([1, 0, 2], [0, 0, -4])
        >>> model.packed(csphase=True)[1].tolist()
        [0.0, 0.0, 4.0]
        """
        return _convert_packed(
            self.cosine, self.sine, normalisation, csphase, inverse=True
        )

    @classmethod
    def from_arrays(cls, values, *, normalisation="4pi", csphase=False):
        """Pack and convert square real coefficient tables to the canonical basis.

        Parameters
        ----------
        values : array_like
            Cosine then sine tables of shape (2, L+1, L+1) with zeros
            above each diagonal and in the order-zero sine column.
        normalisation : {'4pi', 'schmidt', 'orthonormal', 'unnormalised'}, optional
            Input basis. Schmidt semi-normalised and orthonormal coefficients
            are divided by sqrt(2n+1) and sqrt(4 pi), respectively.
            Unnormalised input divides by N_nm = sqrt((2-delta_m0)
            (2n+1) (n-m)!/(n+m)!), without forming its reciprocal.
        csphase : bool, optional
            If True, remove the input phase by reversing every odd order.

        Returns
        -------
        Harmonics
            The same series in the fully normalised, phase-free basis.

        Raises
        ------
        FloatingPointError
            If casting wider input to binary64 overflows or underflows,
            or if basis conversion overflows or rounds a nonzero coefficient
            to zero. Nonzero subnormal results can have reduced precision.
        """
        with np.errstate(over="raise", under="raise"):
            a = _real(values)
        if a.ndim != 3 or a.shape[0] != 2 or a.shape[1] != a.shape[2] or not a.shape[1]:
            raise ValueError("Expected two non-empty square tables")
        if a[1, :, 0].any():
            raise ValueError("Order-zero sine coefficients must vanish")
        if np.any(np.triu(a, 1)):
            raise ValueError("Non-zero coefficients above the diagonal")
        n = a.shape[1] - 1
        index = np.tril_indices(n + 1)
        return cls.from_packed(
            a[0][index], a[1][index], normalisation=normalisation, csphase=csphase
        )

    def arrays(self, *, normalisation="4pi", csphase=False) -> np.ndarray:
        """Return two square tables in the requested output basis.

        The parameters and shape follow :meth:`from_arrays`. Conversion
        reverses the input scaling and leaves the packed series unchanged.
        """
        size = self.degree + 1
        result = np.zeros((2, size, size))
        index = np.tril_indices(size)
        if _unnormalised(normalisation):
            result[0][index], result[1][index] = self.packed(
                normalisation=normalisation, csphase=csphase
            )
            return result
        result[0][index], result[1][index] = self.cosine, self.sine
        with np.errstate(over="raise"):
            return result / _scale(self.degree, normalisation, csphase)


def packed_basis_response(
    cosine,
    sine,
    *,
    normalisation="4pi",
    csphase=False,
    inverse=False,
    standard_deviation=False,
    exponents=None,
):
    """Apply a packed basis conversion to a response or standard deviation.

    Parameters
    ----------
    cosine, sine : array_like or None
        Matching packed triangular vectors. One vector may be None to
        represent unavailable uncertainty. It remains None in the result.
        Supply zero zonal sine entries. For a signed response, each vector
        describes a perturbation due to the same source coordinate.
    normalisation : {'4pi', 'schmidt', 'orthonormal', 'unnormalised'}, optional
        Noncanonical convention, as in :meth:`Harmonics.from_packed`.
    csphase : bool, optional
        Reverse odd-order signs, except for standard deviations.
    inverse : bool, optional
        Convert from canonical to the specified convention when True;
        otherwise convert to canonical.
    standard_deviation : bool, optional
        Use unsigned scaling for nonnegative marginal standard deviations.
    exponents : pair of array_like, optional
        Binary exponents for unnormalised input as in from_packed. For a
        missing channel supply a matching zero exponent vector.

    Returns
    -------
    cosine, sine : numpy.ndarray or None
        Converted responses, in the same coefficient units. Missing inputs
        remain None. No covariance matrix is formed.

    Raises
    ------
    TypeError
        For labelled, masked or non-real inputs, or non-boolean flags.
    ValueError
        For invalid packed vectors, basis names, exponents or negative
        standard deviations.
    FloatingPointError
        If input conversion exceeds the binary64 range, a result overflows
        or a nonzero response or standard deviation rounds to zero.

    Notes
    -----
    For signed responses the linear map is diagonal in the packed Euclidean
    inner product, so its transpose is this same operation, with the same
    direction and phase. Apply to each shared source column separately
    and preserve source identities and signs. Marginal
    standard deviations alone do not determine correlated uncertainty.
    Unnormalised scaling combines mantissas and exponents as for coefficients.

    Examples
    --------
    >>> packed_basis_response([1, 0, 2], None, csphase=True)[0].tolist()
    [1.0, 0.0, -2.0]
    >>> packed_basis_response([1, 0, 2], None, csphase=True,
    ...                       standard_deviation=True)[0].tolist()
    [1.0, 0.0, 2.0]
    """
    if type(inverse) is not bool or type(standard_deviation) is not bool:
        raise TypeError("Expected boolean conversion flags")
    _phase(0, csphase)
    if cosine is None and sine is None:
        raise ValueError("Supply at least one packed vector")

    with np.errstate(over="raise", under="raise"):
        c = None if cosine is None else _real(cosine)
        s = None if sine is None else _real(sine)
    if standard_deviation and any(np.any(v < 0) for v in (c, s) if v is not None):
        raise ValueError("Standard deviations must be nonnegative")

    converted = _convert_packed(
        np.zeros_like(s) if c is None else c,
        np.zeros_like(c) if s is None else s,
        normalisation,
        csphase and not standard_deviation,
        inverse=inverse,
        exponents=exponents,
    )
    if exponents is not None:
        for vector, power in zip((c, s), exponents, strict=True):
            if vector is None and np.any(power):
                raise ValueError("Missing channels require zero exponents")

    return (None if c is None else converted[0], None if s is None else converted[1])
