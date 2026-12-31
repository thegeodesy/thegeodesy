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


def _convert_packed(cosine, sine, normalisation, csphase, *, inverse):
    c, s = _real(cosine), _real(sine)
    if c.ndim != 1 or c.shape != s.shape or not c.size:
        raise ValueError("Expected two matching non-empty vectors")
    degree = (isqrt(8 * c.size + 1) - 3) // 2
    if harmonic_size(degree) != c.size:
        raise ValueError("Incomplete triangular layout")
    n = np.arange(degree + 1)
    if s[n * (n + 1) // 2].any():
        raise ValueError("Order-zero sine coefficients must vanish")
    factors, phase = (
        _normalisation_scale(degree, normalisation),
        _phase(degree, csphase),
    )
    result = np.empty_like(c), np.empty_like(s)
    start = 0
    with np.errstate(over="raise"):
        for n, f in enumerate(factors):
            stop = start + n + 1
            scale = f * phase[: n + 1]
            for vector, out in zip((c, s), result, strict=True):
                if inverse:
                    np.divide(vector[start:stop], scale, out=out[start:stop])
                else:
                    np.multiply(vector[start:stop], scale, out=out[start:stop])
            start = stop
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
    def from_packed(cls, cosine, sine, *, normalisation="4pi", csphase=False):
        """Convert packed cosine and sine vectors to the canonical basis.

        Parameters
        ----------
        cosine, sine : array_like
            Matching triangular vectors in degree-major order, including
            zero order sine entries. Nonzero zonal sine is invalid.
        normalisation : {'4pi', 'schmidt', 'orthonormal'}, optional
            Input basis, as for :meth:`from_arrays`.
        csphase : bool, optional
            Remove the input phase when True.

        Returns
        -------
        Harmonics
            Canonical coefficients. Conversion uses degree rows without
            square tables. The constructor copies the two converted
            packed vectors into read-only storage.

        Examples
        --------
        >>> Harmonics.from_packed([1,0,2], [0,0,-4], csphase=True).cosine.tolist()
        [1.0, 0.0, -2.0]
        """
        return cls(
            *_convert_packed(cosine, sine, normalisation, csphase, inverse=False)
        )

    def packed(self, *, normalisation="4pi", csphase=False):
        """Return copies of the two packed vectors in the requested basis.

        Parameters
        ----------
        normalisation : {'4pi', 'schmidt', 'orthonormal'}, optional
            Output basis. Schmidt and orthonormal output coefficients
            multiply the canonical values by sqrt(2n+1) and sqrt(4 pi),
            respectively.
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
        normalisation : {'4pi', 'schmidt', 'orthonormal'}, optional
            Input basis. Schmidt semi-normalised and orthonormal coefficients
            are divided by sqrt(2n+1) and sqrt(4 pi), respectively.
        csphase : bool, optional
            If True, remove the input phase by reversing every odd order.

        Returns
        -------
        Harmonics
            The same series in the fully normalised, phase-free basis.
        """
        a = _real(values)
        if a.ndim != 3 or a.shape[0] != 2 or a.shape[1] != a.shape[2] or not a.shape[1]:
            raise ValueError("Expected two non-empty square tables")
        if a[1, :, 0].any():
            raise ValueError("Order-zero sine coefficients must vanish")
        if np.any(np.triu(a, 1)):
            raise ValueError("Non-zero coefficients above the diagonal")
        n = a.shape[1] - 1
        c, s = a * _scale(n, normalisation, csphase)
        index = np.tril_indices(n + 1)
        return cls(c[index], s[index])

    def arrays(self, *, normalisation="4pi", csphase=False) -> np.ndarray:
        """Return two square tables in the requested output basis.

        The parameters and shape follow :meth:`from_arrays`. Conversion
        reverses the input scaling and leaves the packed series unchanged.
        """
        size = self.degree + 1
        result = np.zeros((2, size, size))
        index = np.tril_indices(size)
        result[0][index], result[1][index] = self.cosine, self.sine
        with np.errstate(over="raise"):
            return result / _scale(self.degree, normalisation, csphase)
