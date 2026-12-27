"""Split Julian dates and elapsed SI time."""

from dataclasses import dataclass, field

import numpy as np

_DAY_NS = 86_400_000_000_000
_MJD_ORIGIN = 2_400_000.5


def _immutable(array):
    values = np.asarray(array)
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _numeric(value):
    if hasattr(value, "units"):
        raise ValueError("Expected numbers in the specified units")
    masked = np.ma.asarray(value)
    if np.any(masked.mask):
        raise ValueError("Expected unmasked numbers in the specified units")
    values = np.asarray(masked.data)
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Expected finite real numbers")
    return values


def _split(first, second):
    # Split the error-free sum at the nearest integral day. Recover the
    # residual *before* rounding the fraction to keep close epochs distinct.
    a, b = (_numeric(x).astype(float) for x in (first, second))
    if np.any(np.abs(a) > 1e9) or np.any(np.abs(b) > 1e9):
        raise ValueError("Julian date parts outside the supported range")
    total = a + b
    high = total - a
    residual = (a - (total - high)) + (b - high)
    day = np.rint(total)
    fraction = (total - day) + residual
    carry = np.where(fraction >= 0.5, 1, np.where(fraction < -0.5, -1, 0))
    if np.any(np.abs(day + carry) > 1e9):
        raise ValueError("Julian date outside the supported range")
    return _immutable(day + carry), _immutable((total - day - carry) + residual)


@dataclass(frozen=True, eq=False, slots=True)
class Interval:
    """Signed elapsed time at nanosecond resolution.

    Parameters
    ----------
    nanoseconds : int or array_like of int
        Elapsed SI nanoseconds, within the signed 64-bit range. Positive
        intervals advance a clock. Scalars broadcast over epoch arrays.

    Raises
    ------
    ValueError
        For masks, fractional counts or values outside the supported range.
    """

    nanoseconds: np.ndarray

    def __post_init__(self):
        ns = _numeric(self.nanoseconds)
        if ns.dtype.kind not in "iu" or np.any(ns > np.iinfo(np.int64).max):
            raise ValueError("Expected signed 64-bit nanosecond counts")
        object.__setattr__(self, "nanoseconds", _immutable(ns.astype(np.int64)))

    def __deepcopy__(self, memo):
        return self

    @property
    def seconds(self):
        """Elapsed SI seconds as floats. Long spans may lose nanoseconds."""
        return self.nanoseconds / 1e9


@dataclass(frozen=True, eq=False, slots=True)
class Epoch:
    """Represent one instant or an ordered array of instants on a named scale.

    Parameters
    ----------
    jd1, jd2 : array_like of float
        Broadcastable Julian date parts in days. The second part defaults
        to zero. Supply small offsets separately to preserve resolution.
        Each part and the normalised day must be within ±10⁹ days.
    scale : {'tai', 'tt'}
        International Atomic Time or Terrestrial Time. Required.
    precision : int, optional
        Fractional second digits for display (0 to 9, default 9). This
        does not round stored epochs.

    Raises
    ------
    ValueError
        If the inputs are masked, nonfinite, incompatible or out of range.
    OverflowError
        If a difference exceeds the range of signed 64-bit nanoseconds.

    Notes
    -----
    The Julian date is the sum of an integral day and a fraction in
    [-0.5, 0.5). The Modified Julian Date subtracts 2 400 000.5 days [1]_.
    Arithmetic keeps the two parts separate. Differences round once to
    the nearest nanosecond. Comparison and subtraction require like scales.

    References
    ----------
    .. [1] IAU SOFA Board (2023). SOFA Time Scale and Calendar Tools,
       C edition, revision 1.63, pp. 9-10 (Julian dates).
       https://www.iausofa.org/s/sofa_ts_c.pdf

    Examples
    --------
    >>> from thegeodesy.referencing import Epoch, Interval
    >>> start = Epoch(2451545, scale="tt")
    >>> end = start + Interval([0, 1, 2])
    >>> (end - start).nanoseconds.tolist()
    [0, 1, 2]
    """

    jd1: np.ndarray
    jd2: np.ndarray = 0.0
    scale: str = field(kw_only=True)
    precision: int = field(default=9, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.scale, str) or self.scale not in ("tai", "tt"):
            raise ValueError("Expected scale 'tai' or 'tt'")
        if type(self.precision) is not int or not 0 <= self.precision <= 9:
            raise ValueError("Expected precision from 0 to 9")
        first, second = _split(self.jd1, self.jd2)
        object.__setattr__(self, "jd1", first)
        object.__setattr__(self, "jd2", second)

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def from_mjd(cls, mjd, *, scale, precision=9):
        """Construct epochs from Modified Julian Dates in days on one scale."""
        return cls(_MJD_ORIGIN, mjd, scale=scale, precision=precision)

    @property
    def mjd(self):
        """Modified Julian Dates in days, rounded to one float per epoch."""
        return (self.jd1 - _MJD_ORIGIN) + self.jd2

    @property
    def shape(self):
        """Shape of the epoch array, or an empty tuple for a scalar."""
        return self.jd1.shape

    def __getitem__(self, index):
        return Epoch(
            self.jd1[index], self.jd2[index], scale=self.scale, precision=self.precision
        )

    def _difference(self, other):
        if not isinstance(other, Epoch):
            raise TypeError("Expected another epoch")
        if self.scale != other.scale:
            raise ValueError("Epoch scales differ")
        return self.jd1 - other.jd1, self.jd2 - other.jd2

    def __lt__(self, other):
        days, fraction = self._difference(other)
        return (days < 0) | ((days == 0) & (fraction < 0))

    def __le__(self, other):
        return ~(other < self)

    def __eq__(self, other):
        if not isinstance(other, Epoch):
            return NotImplemented
        days, fraction = self._difference(other)
        return (days == 0) & (fraction == 0)

    def __ne__(self, other):
        return ~(self == other) if isinstance(other, Epoch) else NotImplemented

    def __sub__(self, other):
        days, fraction = self._difference(other)
        nanos = np.rint(fraction * _DAY_NS).astype(np.int64)
        whole = days.astype(np.int64)
        # Only the two outer days can overflow before adding the residual.
        if np.any(np.abs(whole) >= np.iinfo(np.int64).max // _DAY_NS):
            result = whole.astype(object) * _DAY_NS + nanos.astype(object)
            try:
                return Interval(np.asarray(result, dtype=np.int64))
            except OverflowError as exc:
                raise OverflowError("Interval exceeds the nanosecond range") from exc
        return Interval(whole * _DAY_NS + nanos)

    def __add__(self, interval):
        if not isinstance(interval, Interval):
            return NotImplemented
        days, nanos = np.divmod(interval.nanoseconds, _DAY_NS)
        # Shift integer ticks, retaining the sub-nanosecond residual.
        # Floating day fractions alone drift across the midnight boundary.
        ticks = np.rint(self.jd2 * _DAY_NS).astype(np.int64)
        remainder = self.jd2 - ticks / _DAY_NS
        carry, ticks = np.divmod(ticks + nanos + _DAY_NS // 2, _DAY_NS)
        return Epoch(
            self.jd1 + days + carry,
            (ticks - _DAY_NS // 2) / _DAY_NS + remainder,
            scale=self.scale,
            precision=self.precision,
        )
