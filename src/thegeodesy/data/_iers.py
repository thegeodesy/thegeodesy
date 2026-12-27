"""Local daily orientation records from IERS 20 C04 and finals2000A."""

import re
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np

_ORIGIN = date(1858, 11, 17)


def _column(value, name, *, flag=False):
    if hasattr(value, "units"):
        raise ValueError(f"Supply numeric values in the specified units for {name}")
    data = np.ma.asarray(value)
    if data.ndim != 1 or not data.size or np.any(data.mask):
        raise ValueError(f"Missing or invalid column {name}")
    if flag:
        if data.dtype.kind != "U":
            raise ValueError(f"Expected text flags in {name}")
        array = data.data
    else:
        if data.dtype.kind not in "iuf" or not np.isfinite(data.data).all():
            raise ValueError(f"Expected finite values in {name}")
        with np.errstate(over="ignore"):
            array = data.data.astype(float)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} exceeds the float64 range")
    return np.frombuffer(array.tobytes(), dtype=array.dtype)


@dataclass(frozen=True, eq=False, slots=True)
class IERSTable:
    """Daily pole and rotation records from one identified source.

    Parameters
    ----------
    series : {'IERS A', 'IERS B'}
        Rapid and forecast data from finals2000A or final C04 records.
    data_version : str
        Edition supplied by the caller, for example a data package version.
    source_sha256 : str
        Lowercase SHA-256 digest of the original bytes.
    mjd : array_like of float
        Consecutive integer Modified Julian Dates at 0 h UTC.
    x, y : array_like of float
        IERS polar motion coordinates in arcseconds.
    ut1_utc : array_like of float
        UT1 minus UTC in seconds.
    pole_flags, ut1_flags : array_like of str
        Separate quality flags for pole and rotation. B denotes final
        values. For A, I denotes observed values and P predictions.

    Raises
    ------
    ValueError
        If columns are incomplete, mask values, differ in length or
        include observed values after predictions.
    """

    series: str
    data_version: str
    source_sha256: str
    mjd: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ut1_utc: np.ndarray
    pole_flags: np.ndarray
    ut1_flags: np.ndarray

    def __post_init__(self):
        if self.series not in ("IERS A", "IERS B"):
            raise ValueError("Unrecognised IERS series")
        if not isinstance(self.data_version, str) or not self.data_version.strip():
            raise ValueError("Supply the data edition")
        if not isinstance(self.source_sha256, str) or not re.fullmatch(
            "[0-9a-f]{64}", self.source_sha256
        ):
            raise ValueError("Invalid source digest")
        for name in ("mjd", "x", "y", "ut1_utc", "pole_flags", "ut1_flags"):
            column = _column(getattr(self, name), name, flag=name.endswith("flags"))
            object.__setattr__(self, name, column)
            if column.shape != self.mjd.shape:
                raise ValueError(f"Length mismatch in {name}")
        if np.any(self.mjd % 1) or not np.all(np.diff(self.mjd) == 1):
            raise ValueError("Expected consecutive UTC midnights")
        for flags in (self.pole_flags, self.ut1_flags):
            allowed = ("B",) if self.series == "IERS B" else ("I", "P")
            if not np.all(np.isin(flags, allowed)):
                raise ValueError("Missing or unknown IERS quality flag")
            if np.any((flags[:-1] == "P") & (flags[1:] == "I")):
                raise ValueError("Observed IERS values follow predictions")

    def __deepcopy__(self, memo):
        return self


def _number(field, digits):
    if not re.fullmatch(rf" *[+-]?[0-9]+\.[0-9]{{{digits}}}", field):
        raise ValueError(f"Invalid fixed-width field {field!r}")
    return float(field)


def _c04(text):
    if len(text) < 62 or int(text[12:16]) != 0:
        raise ValueError("Expected a C04 midnight record")
    day = date(int(text[:4]), int(text[4:8]), int(text[8:12]))
    return (
        day,
        _number(text[16:26], 2),
        _number(text[26:38], 6),
        _number(text[38:50], 6),
        _number(text[50:62], 7),
        "B",
        "B",
    )


def _finals(text):
    mjd = _number(text[7:15], 2)
    year = int(text[:2]) + (1900 if mjd < 51544 else 2000)
    day = date(year, int(text[2:4]), int(text[4:6]))
    if not text[15:].strip():
        # finals2000A can end with dated placeholders beyond its forecast.
        return day, mjd, None
    if len(text) < 68 or any(text[i] != " " for i in (6, 15, 17, 36, 55, 56)):
        raise ValueError("Invalid finals2000A field positions")
    return (
        day,
        mjd,
        _number(text[18:27], 6),
        _number(text[37:46], 6),
        _number(text[58:68], 7),
        text[16],
        text[57],
    )


def _read(path, version, expected, series, parse):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f"{series} checksum mismatch")
    records = []
    previous = None
    ended = False
    for number, text in enumerate(raw.decode("ascii").splitlines(), start=1):
        if not text.strip() or text.startswith("#"):
            continue
        try:
            day, mjd, x, *rest = parse(text)
            if (day - _ORIGIN).days != mjd:
                raise ValueError("Calendar date and midnight MJD disagree")
            if previous is not None and mjd != previous + 1:
                raise ValueError("Expected consecutive UTC midnights")
            previous = mjd
            if x is None:
                ended = True
                continue
            if ended:
                raise ValueError("Data follow empty forecast rows")
            records.append((mjd, x, *rest))
        except ValueError as exc:
            raise ValueError(f"{series} line {number}: {exc}") from exc

    if not records:
        raise ValueError(f"No {series} records")
    return IERSTable(series, version, digest, *zip(*records, strict=True))


def read_iers_b(path, *, version, expected_sha256=None):
    """Read final pole coordinates and UT1 minus UTC from a local 20 C04 file.

    Parameters
    ----------
    path : path-like
        IERS 20 C04, 0 h UTC, fixed-width text. Only the first 62
        columns, through UT1 minus UTC, enter the result.
    version : str
        Source edition to retain with the records.
    expected_sha256 : str, optional
        Require this exact digest before parsing. By default record the
        digest without comparing it to an external value.

    Returns
    -------
    IERSTable
        Final daily polar motion in arcseconds and UT1 minus UTC in seconds.

    Raises
    ------
    ValueError
        If the digest, dates, grid or required fields are invalid.

    References
    ----------
    .. [1] IERS Earth Orientation Centre. EOP 20 C04, 0 h UTC,
       format description. https://hpiers.obspm.fr/eoppc/eop/eopc04/readme
    """
    return _read(path, version, expected_sha256, "IERS B", _c04)


def read_iers_a(path, *, version, expected_sha256=None):
    """Read Bulletin A values and separate quality flags from finals2000A.

    Parameters
    ----------
    path : path-like
        Local fixed-width finals2000A file [1]_. Columns 1-68 carry
        the required data. Embedded final estimates are ignored.
    version : str
        Source edition to retain with the records.
    expected_sha256 : str, optional
        Required SHA-256 checksum. By default record the observed digest.

    Returns
    -------
    IERSTable
        Daily polar motion in arcseconds and UT1 minus UTC in seconds,
        excluding any trailing blank forecasts.

    Raises
    ------
    ValueError
        For inconsistent dates, flags, required fields or digests.

    References
    ----------
    .. [1] IERS Rapid Service/Prediction Centre, USNO. File format for
       finals2000A, columns 1-68. https://maia.usno.navy.mil/ser7/readme.finals2000A
    """
    return _read(path, version, expected_sha256, "IERS A", _finals)
