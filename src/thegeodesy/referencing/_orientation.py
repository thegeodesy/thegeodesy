"""Interpolation of identified daily polar motion and Earth rotation records."""

from dataclasses import dataclass, field
from functools import lru_cache

import erfa
import numpy as np

from thegeodesy.data import IERSTable

from ._clock import _leap_digest
from ._epochs import Epoch, _immutable, _numeric, _split


def _utc_day(epochs):
    if not isinstance(epochs, Epoch) or epochs.scale != "utc" or not epochs.jd1.size:
        raise ValueError("Expected nonempty UTC epochs")
    # jd2 is in [-0.5, 0.5). A single rounded MJD can move the last
    # nanosecond to the following day.
    return epochs.jd1 - 2400001


@dataclass(frozen=True, eq=False, slots=True)
class RotationTime:
    """Two-part UT1 Julian dates and TT minus UT1 in SI seconds."""

    jd1: np.ndarray
    jd2: np.ndarray
    tt_minus_ut1: np.ndarray

    def __post_init__(self):
        first, second = _split(self.jd1, self.jd2)
        delta = _numeric(self.tt_minus_ut1)
        if first.shape != delta.shape:
            raise ValueError("Expected one TT minus UT1 offset per epoch")
        object.__setattr__(self, "jd1", first)
        object.__setattr__(self, "jd2", second)
        object.__setattr__(self, "tt_minus_ut1", _immutable(delta))

    def __deepcopy__(self, memo):
        return self

    @property
    def mjd(self):
        """UT1 Modified Julian Dates rounded to a single float per instant."""
        return (self.jd1 - erfa.DJM0) + self.jd2


@dataclass(frozen=True, eq=False, slots=True)
class EarthOrientation:
    """A continuous UTC grid selected for polar motion or rotation time.

    Parameters
    ----------
    final : IERSTable
        Final C04 records. These always take precedence over Bulletin A.
    bulletin : IERSTable, optional
        Bulletin A records for extending the final grid.
    component : {'ut1', 'pole'}, optional
        Quality flags that govern the extension. Default is 'ut1'.
    policy : {'final', 'rapid', 'predicted'}, optional
        Most provisional data to include. The default uses only C04.

    Attributes
    ----------
    mjd, days : ndarray
        Modified Julian Dates and calendar labels at UTC midnights.
    x, y : ndarray
        IERS pole coordinates in arcseconds. On an extended grid the
        component policy applies only to the selected observable.
    ut1_utc, tai_utc : ndarray
        Midnight offsets in seconds, first scale minus second.

    Raises
    ------
    ValueError
        For incompatible tables, gaps or an unknown component or policy.

    Notes
    -----
    Use `select_orientation` to choose the least provisional grid covering
    a particular set of observations. The last midnight is an interpolation
    endpoint only.
    """

    final: IERSTable
    bulletin: IERSTable | None = None
    component: str = "ut1"
    policy: str = "final"
    mjd: np.ndarray = field(init=False, repr=False)
    days: np.ndarray = field(init=False, repr=False)
    x: np.ndarray = field(init=False, repr=False)
    y: np.ndarray = field(init=False, repr=False)
    ut1_utc: np.ndarray = field(init=False, repr=False)
    tai_utc: np.ndarray = field(init=False, repr=False)
    leap_seconds_sha256: str = field(init=False)
    _rapid_end: int = field(init=False)

    def __post_init__(self):
        if self.component not in ("pole", "ut1"):
            raise ValueError("Expected 'pole' or 'ut1'")
        if self.policy not in ("final", "rapid", "predicted"):
            raise ValueError("Expected 'final', 'rapid' or 'predicted'")
        final, bulletin = self.final, self.bulletin
        if (
            not isinstance(final, IERSTable)
            or final.series != "IERS B"
            or len(final.mjd) < 2
        ):
            raise ValueError("Expected at least two IERS B midnights")
        if bulletin is not None and (
            not isinstance(bulletin, IERSTable) or bulletin.series != "IERS A"
        ):
            raise ValueError("Expected IERS A extension")

        start = stop = rapid = 0
        if self.policy != "final" and bulletin is not None:
            start = np.searchsorted(bulletin.mjd, final.mjd[-1], side="right")
            flags = (
                bulletin.pole_flags if self.component == "pole" else bulletin.ut1_flags
            )
            rapid = np.count_nonzero(flags[start:] == "I")
            stop = start + rapid if self.policy == "rapid" else len(flags)
            if stop > start and bulletin.mjd[start] != final.mjd[-1] + 1:
                raise ValueError(
                    "Expected consecutive UTC midnights from IERS B into IERS A"
                )

        object.__setattr__(self, "_rapid_end", len(final.mjd) - 1 + rapid)
        for name in ("mjd", "x", "y", "ut1_utc"):
            data = getattr(final, name)
            if stop > start:
                data = _immutable(
                    np.concatenate((data, getattr(bulletin, name)[start:stop]))
                )
            object.__setattr__(self, name, data)

        digest = _leap_digest()
        year, month, day, _ = erfa.jd2cal(erfa.DJM0, self.mjd)
        offsets = erfa.dat(year, month, day, 0.0)
        if digest != _leap_digest():
            raise RuntimeError("UTC table changed while constructing orientation grid")
        object.__setattr__(self, "leap_seconds_sha256", digest)
        object.__setattr__(self, "tai_utc", _immutable(offsets))
        days = np.datetime64("1858-11-17") + self.mjd.astype("timedelta64[D]")
        object.__setattr__(self, "days", _immutable(days))

    def __deepcopy__(self, memo):
        return self

    @property
    def tt_utc(self):
        """TT minus UTC at every midnight, in seconds."""
        return self.tai_utc + 32.184

    @property
    def inputs_sha256(self):
        """Identify every Earth orientation file contributing to this grid."""
        inputs = {"iers_b": self.final.source_sha256}
        if len(self.mjd) > len(self.final.mjd):
            inputs["iers_a"] = self.bulletin.source_sha256
        return inputs

    @property
    def metadata(self):
        """Return file editions, inclusive grid bounds and least certain status."""
        details = dict(
            source="IERS B",
            status="final",
            data_version=self.final.data_version,
            first_midnight_utc=str(self.days[0]),
            last_midnight_utc=str(self.days[-1]),
        )
        if len(self.mjd) > len(self.final.mjd):
            details.update(
                source="IERS B + IERS A",
                status="predicted" if self._rapid_end < len(self.mjd) - 1 else "rapid",
                final_last_midnight_utc=str(self.days[len(self.final.mjd) - 1]),
                rapid_last_midnight_utc=str(self.days[self._rapid_end]),
            )
            if self.bulletin.data_version != self.final.data_version:
                details["bulletin_version"] = self.bulletin.data_version
        return details

    def check_coverage(self, epochs, *, previous_day=False):
        """Require both bracketing UTC midnights and optionally the preceding day."""
        dates = _utc_day(epochs)
        if epochs.leap_seconds_sha256 != self.leap_seconds_sha256:
            raise ValueError("UTC table differs between epochs and grid")
        start = int(bool(previous_day))
        if np.any(dates < self.mjd[start]) or np.any(dates >= self.mjd[-1]):
            info = self.metadata
            raise ValueError(
                f"Epoch outside {info['status']} {info['source']} coverage "
                f"[{self.days[start]}, {self.days[-1]}) UTC"
            )

    def status(self, epochs):
        """Classify each interval by the less certain of its endpoints."""
        self.check_coverage(epochs)
        dates = _utc_day(epochs)
        return np.where(
            dates < self.final.mjd[-1],
            "final",
            np.where(dates < self.mjd[self._rapid_end], "rapid", "predicted"),
        )

    def _brackets(self, epochs, component):
        self.check_coverage(epochs)
        if self.component != component and len(self.mjd) > len(self.final.mjd):
            raise ValueError(f"Select the grid using {component} quality flags")
        index = (_utc_day(epochs) - self.mjd[0]).astype(np.intp)
        return index, epochs.jd2 + 0.5

    def pole(self, epochs):
        """Interpolate the IERS x and y coordinates at UTC epochs.

        Parameters
        ----------
        epochs : Epoch
            UTC times with complete daily coverage. May repeat.

        Returns
        -------
        x, y : ndarray or float
            Polar motion in arcseconds, in input order and shape. Each
            pair is a linear interpolation in fractional UTC days.
        """
        i, fraction = self._brackets(epochs, "pole")
        return tuple(
            (1 - fraction) * v[i] + fraction * v[i + 1] for v in (self.x, self.y)
        )

    def rotation(self, epochs):
        """Evaluate UT1 and the offset from terrestrial time at UTC epochs.

        Parameters
        ----------
        epochs : Epoch
            UTC times within the selected grid, in any order.

        Returns
        -------
        RotationTime
            Two-part UT1 Julian dates and TT minus UT1 in seconds.

        Notes
        -----
        A leap second changes both UT1 minus UTC and TAI minus UTC.
        Subtracting the latter from the former gives a continuous
        difference D = UT1 minus TAI. Interpolate D linearly between UTC
        midnights, then use UT1 = TAI + D [1]_ and TT minus UT1 = 32.184
        seconds minus D. This daily model excludes subdaily corrections.

        References
        ----------
        .. [1] IAU SOFA Board (2023). SOFA Time Scale and Calendar Tools,
           C edition, revision 1.63, iauTaiut1, note 2.
           https://www.iausofa.org/s/sofa_ts_c.pdf
        """
        i, fraction = self._brackets(epochs, "ut1")
        offsets = self.ut1_utc - self.tai_utc
        delta = (1 - fraction) * offsets[i] + fraction * offsets[i + 1]
        tai = epochs.to_scale("tai")
        if tai.history[-1].leap_seconds_sha256 != self.leap_seconds_sha256:
            raise RuntimeError("UTC table changed since grid construction")
        first, second = erfa.taiut1(tai.jd1, tai.jd2, delta)
        return RotationTime(first, second, 32.184 - delta)


@lru_cache(maxsize=8)
def _grid(final, bulletin, component, policy, leap_digest):
    return EarthOrientation(final, bulletin, component, policy)


def select_orientation(
    epochs, final, *, bulletin=None, component, policy="final", previous_day=False
):
    """Select the least provisional grid covering every requested UTC interval.

    Parameters
    ----------
    epochs : Epoch
        Nonempty UTC epochs.
    final : IERSTable
        Final C04 table.
    bulletin : IERSTable, optional
        Bulletin A data to extend the final table when permitted.
    component : {'ut1', 'pole'}
        Select by the corresponding set of Bulletin A flags.
    policy : {'final', 'rapid', 'predicted'}, optional
        Least certain allowed quality. Defaults to final C04 values.
    previous_day : bool, optional
        Require a row before the first observation day, default False.

    Returns
    -------
    EarthOrientation
        Cached daily grid. No downloads or extrapolation are performed.

    Raises
    ------
    ValueError
        If an observation lacks coverage under the requested policy.
    """
    if policy not in ("final", "rapid", "predicted"):
        raise ValueError("Expected 'final', 'rapid' or 'predicted'")
    last = np.max(_utc_day(epochs))
    digest = _leap_digest()
    grid = _grid(final, None, component, "final", digest)
    if last >= grid.mjd[-1] and policy != "final" and bulletin is not None:
        grid = _grid(final, bulletin, component, "rapid", digest)
        if last >= grid.mjd[-1] and policy == "predicted":
            grid = _grid(final, bulletin, component, "predicted", digest)
    grid.check_coverage(epochs, previous_day=previous_day)
    return grid
