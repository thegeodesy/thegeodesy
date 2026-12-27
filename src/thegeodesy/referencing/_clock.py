"""Calendar encoding and named clock transformations through ERFA."""

import hashlib
import re
import warnings
from dataclasses import dataclass

import erfa
import numpy as np

_ISO = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2}):(\d{2}(?:\.\d{1,9})?)(Z)?)?",
    re.ASCII,
)


def _validate_scale(scale):
    if not isinstance(scale, str) or scale not in ("utc", "tai", "tt"):
        raise ValueError("Expected scale 'utc', 'tai' or 'tt'")


def _leap_digest():
    rows = erfa.leap_seconds.get()
    canonical = rows.astype([("year", "<i4"), ("month", "<i4"), ("tai_utc", "<f8")])
    return hashlib.sha256(canonical.tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class ClockConversion:
    """One scale conversion, with the ERFA release and UTC table identity.

    The digest covers ordered year, month and TAI minus UTC fields in
    ERFA's active table. It is absent for conversions independent of UTC.
    """

    source: str
    target: str
    erfa_version: str
    leap_seconds_sha256: str | None

    def __post_init__(self):
        _validate_scale(self.source)
        _validate_scale(self.target)
        if (
            self.source == self.target
            or not isinstance(self.erfa_version, str)
            or not self.erfa_version
        ):
            raise ValueError("Invalid clock conversion")
        digest = self.leap_seconds_sha256
        if "utc" in (self.source, self.target):
            if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Expected a UTC table digest")
        elif digest is not None:
            raise ValueError("Unexpected UTC table digest")


def _convert(source, target, first, second):
    utc = "utc" in (source, target)
    digest = _leap_digest() if utc else None
    if source == "utc":
        first, second = erfa.utctai(first, second)
    elif source == "tt":
        first, second = erfa.tttai(first, second)
    if target == "utc":
        first, second = erfa.taiutc(first, second)
    elif target == "tt":
        first, second = erfa.taitt(first, second)
    if utc and _leap_digest() != digest:
        raise RuntimeError("ERFA leap second table changed during conversion")
    return (
        first,
        second,
        ClockConversion(source, target, erfa.version.erfa_version, digest),
    )


def _calendar(values, scale):
    _validate_scale(scale)
    strings = np.ma.asarray(values)
    if strings.dtype.kind != "U" or np.any(strings.mask):
        raise ValueError("Expected unmasked ISO calendar strings")
    fields = np.empty((6, strings.size))
    for i, value in enumerate(strings.data.flat):
        match = _ISO.fullmatch(value)
        if not match or (match[7] and scale != "utc"):
            raise ValueError(f"Invalid ISO calendar label for {scale}: {value!r}")
        fields[:, i] = match.groups(default="0")[:6]

    y, m, d, hour, minute, sec = fields.reshape((6, *strings.shape))
    first, second, status = erfa.ufunc.dtf2d(
        scale.upper(),
        y.astype(int),
        m.astype(int),
        d.astype(int),
        hour.astype(int),
        minute.astype(int),
        sec,
    )
    if np.any((status < 0) | (status >= 2)):
        raise ValueError("Invalid calendar date, clock time or leap second")
    if np.any(status == 1):
        warnings.warn(
            "Dubious year for UTC in the ERFA leap second table",
            erfa.ErfaWarning,
            stacklevel=3,
        )
    return first, second


def _historical_utc(first, second, precision):
    # Before 1972 a UTC step could be a fraction of a second. ERFA d2dtf
    # only recognises large steps. Invert dtf2d's day fraction directly:
    # the clock label noon represents 43200 / (86400 + step).
    y, m, d, fraction = erfa.jd2cal(first, second)
    _, noon = erfa.dtf2d("UTC", y, m, d, 12, 0, 0.0)
    length = 43200 / noon
    factor = 10**precision
    ticks = int(np.rint(fraction * length * factor))
    if ticks >= round(length, 9) * factor:
        y, m, d, _ = erfa.jd2cal(first, second + 1)
        ticks = 0
    whole, sub = divmod(ticks, factor)
    minute, sec = divmod(whole, 60)
    if minute == 1440:
        minute, sec = 1439, 60
    hour, minute = divmod(minute, 60)
    suffix = f".{sub:0{precision}d}" if precision else ""
    return f"{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{sec:02}{suffix}"


def _labels(scale, first, second, precision):
    year, month, day, clock = erfa.d2dtf(scale.upper(), precision, first, second)
    result = np.empty(np.shape(year), dtype="U29")
    for index in np.ndindex(result.shape):
        if scale == "utc" and first[index] < 2441318:
            result[index] = _historical_utc(first[index], second[index], precision)
            continue
        y, m, d, t = year[index], month[index], day[index], clock[index]
        if not 0 <= y <= 9999:
            raise ValueError("A four-digit calendar year is required")
        fraction = f".{t['f']:0{precision}d}" if precision else ""
        result[index] = (
            f"{y:04}-{m:02}-{d:02}T{t['h']:02}:{t['m']:02}:{t['s']:02}{fraction}"
        )
    return result if result.ndim else result.item()
