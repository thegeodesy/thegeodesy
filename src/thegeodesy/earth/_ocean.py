"""Displacement from station ocean loading coefficients, IERS TN 36."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from thegeodesy import u
from thegeodesy.celestial._iers import _loading_arguments
from thegeodesy.conventions._ocean import LINES
from thegeodesy.gravity import spherical_frame
from thegeodesy.gravity._normal import _values
from thegeodesy.referencing import Epoch

from ._admittance import expand_admittance
from ._constituents import _labels, synthesise_constituents

# Identify the Table 7.5 columns by argument, independently of row order.
_ANCHORS = {
    "M2": (2, 0, 0, 0, 0, 0),
    "S2": (2, 2, -2, 0, 0, 0),
    "N2": (2, -1, 0, 1, 0, 0),
    "K2": (2, 2, 0, 0, 0, 0),
    "K1": (1, 1, 0, 0, 0, 0),
    "O1": (1, -1, 0, 0, 0, 0),
    "P1": (1, 1, -2, 0, 0, 0),
    "Q1": (1, -2, 0, 1, 0, 0),
    "MF": (0, 2, 0, 0, 0, 0),
    "MM": (0, 1, 0, -1, 0, 0),
    "SSA": (0, 0, 2, 0, 0, 0),
}
# In Table 7.5 order the negative heights of O1, P1 and Q1
# turn +i into -i. For Mf, Mm and Ssa the two minus signs cancel.
_TURNS = (0, 0, 0, 0, 1, -1, -1, -1, 0, 0, 0)
_CODES = np.array([row[:6] for row in LINES])
_HEIGHTS = np.array([row[6] for row in LINES]) * u.m
_NAMES = tuple(str(row[:6]) for row in LINES)
_RULES = {0: ("linear", 2), 1: ("cubic", 1), 2: ("cubic", 0)}


@dataclass(frozen=True, slots=True, eq=False)
class OceanLoadingDisplacement:
    """Local ocean tidal loading displacement and the station inputs.

    Attributes
    ----------
    radial, west, south : pint.Quantity
        Signed displacement in metres, positive outwards, westwards and
        southwards respectively. Each has the shape of the input epochs.
    epochs : Epoch
        Input instants in their original time scale.
    amplitudes, lags : pint.Quantity
        Station amplitudes in metres and Greenwich lags in radians, both
        in radial, west, south row order.
    waves : tuple of str
        Column names in the original order, normalised to upper case.
    geocentre : bool
        Whether the coefficients already include geocentre motion.
    edition : str
        Convention and numerical table used for the prediction.
    """

    edition: ClassVar[str] = "IERS TN 36, section 7.1.2, HARDISP v1.3.0 package"
    radial: u.Quantity
    west: u.Quantity
    south: u.Quantity
    epochs: Epoch
    amplitudes: u.Quantity
    lags: u.Quantity
    waves: tuple[str, ...]
    geocentre: bool

    def xyz(self, latitude: u.Quantity, longitude: u.Quantity) -> u.Quantity:
        r"""Rotate the local loading displacement into terrestrial XYZ.

        Parameters
        ----------
        latitude, longitude : pint.Quantity
            Scalar geocentric latitude (within ±90 degrees) and east
            longitude of the station in angular units. At a pole use the
            reference meridian of the supplied coefficients.

        Returns
        -------
        pint.Quantity
            Displacement to add in metres, with XYZ on the final axis.
            The origin convention of the coefficients is preserved.

        Raises
        ------
        TypeError, ValueError
            For missing or invalid angle units, non-scalar or non-finite
            angles or a latitude outside the stated range.

        Notes
        -----
        The BLQ axes give :math:`R\hat r-W\hat e-S\hat n` in the
        spherical basis. Longitude only rotates the local axes.
        """
        basis = spherical_frame(latitude, longitude)
        if basis.shape != (3, 3):
            raise ValueError("Supply scalar station angles")
        local = np.stack(
            (
                _values(self.radial, u.m),
                -_values(self.south, u.m),
                -_values(self.west, u.m),
            ),
            axis=-1,
        )
        with np.errstate(over="raise", invalid="raise"):
            return (local @ basis) * u.m


def _ocean_translation(epochs, waves, coefficients):
    """Crust origin relative to CM, TN 36 Eq. 7.17, eleven waves only."""
    angles, _ = _loading_arguments(epochs)
    phase = angles @ np.asarray(tuple(_ANCHORS.values())).T
    phase += np.asarray(_TURNS) * (np.pi / 2)
    pairs = coefficients[[waves.index(name) for name in _ANCHORS]]
    return np.cos(phase) @ pairs[:, :, 0] + np.sin(phase) @ pairs[:, :, 1]


def _expand(coefficients, frequencies):
    # The generic interpolator preserves anchor amplitudes. Fold the
    # potential sign into the anchor phase just as for the inferred lines.
    return [
        expand_admittance(
            component * u.m,
            lines=_NAMES,
            frequencies=frequencies * 360,
            heights=_HEIGHTS,
            bands=_CODES[:, 0],
            anchors=tuple(map(str, _ANCHORS.values())),
            offsets=_TURNS,
            rules=_RULES,
        )
        for component in coefficients
    ]


def _predict(coefficients, angles, rates):
    # Each epoch defines its own phases. Group only identical interpolation
    # grids so the result does not depend on the start of the series.
    dates = angles.reshape(-1, 6)
    speed = rates.reshape(-1, 6)
    result = np.empty((3, len(dates)))
    for start in range(0, len(dates), 1024):
        block = slice(start, start + 1024)
        # ADMINT defines its frequency coordinate in single precision
        # cycles/day. Interpolate and sum in double precision.
        grid = np.einsum("ij,kj->ik", speed[block], _CODES).astype(np.float32)
        unique, groups = np.unique(grid, axis=0, return_inverse=True)
        phase = np.exp(1j * np.einsum("ij,kj->ik", dates[block], _CODES))
        for i, frequencies in enumerate(unique):
            ids = np.flatnonzero(groups == i)
            z = phase[ids]
            for axis, spectrum in enumerate(
                _expand(coefficients, frequencies.astype(float))
            ):
                result[axis, start + ids] = synthesise_constituents(
                    spectrum, z, waves=_NAMES, phasor_waves=_NAMES
                ).magnitude
    return result.reshape((3, *angles.shape[:-1]))


def iers2010_ocean_loading(
    epochs: Epoch,
    *,
    amplitudes: u.Quantity,
    lags: u.Quantity,
    waves: Sequence[str],
    geocentre: bool,
    already_applied: bool,
) -> OceanLoadingDisplacement:
    r"""Predict three-component ocean tidal loading from station harmonics.

    Parameters
    ----------
    epochs : Epoch
        One or more instants in [1972, 2050) UTC, in any order. TAI
        and TT are converted as needed. Check the active leap-second
        table. UTC labels during an inserted second are unsupported.
    amplitudes : pint.Quantity
        Non-negative lengths of shape (3, 11) for one station. Use BLQ
        row order, radial, west, south, and supply all eleven waves.
    lags : pint.Quantity
        Greenwich phase lags of shape (3, 11), in the same order as
        amplitudes. Use angular units, e.g. degrees for BLQ.
    waves : sequence of str
        Column names M2, S2, N2, K2, K1, O1, P1, Q1, Mf, Mm and Ssa,
        in the supplied order. Case is ignored.
    geocentre : bool
        Declare whether the coefficients include geocentre motion.
        Use True for coefficients relative to the centre of mass of
        the whole Earth system and False for crust-fixed coefficients.
        No translation is inferred or added.
    already_applied : bool
        Confirm with False that ocean tidal loading is absent from the
        position to which the result will be added.

    Returns
    -------
    OceanLoadingDisplacement
        Signed metre components to add once. HARDISP prints radial,
        south, west, reversing the two horizontal BLQ rows.

    Raises
    ------
    TypeError, ValueError
        For invalid times, units, shapes, wave sets or conventions, or
        for masked, non-finite or complex coefficients.
    FloatingPointError
        If conversion or harmonic arithmetic exceeds numerical range.

    Notes
    -----
    In Eq. 7.15 of [1]_ a lag L enters as :math:`A\cos(\chi-L)`.
    Interpolate :math:`A\exp(-iL)/|H|` against frequency by species.
    Here H is signed potential height. Use linear interpolation for the
    three long-period anchors and cubic splines for each four-anchor
    band, holding the ends constant. Multiply the result by
    :math:`H i^{2-m}` for species m before synthesis. This includes
    the long-period sign reversal [2]_. The 342 lines already include
    satellites. Do not apply an additional nodal correction.

    Follow the corrected HARDISP convention [3]_ for mean lunar time,
    UTC clock angle minus lunar elongation. Use TT Delaunay arguments
    from ERFA and the TDFRPH rates. Only the interpolation frequencies
    are rounded to binary32 cycles per day as in ADMINT. Evaluate each
    epoch directly in double precision, with the active leap table,
    instead of advancing the initial phases at fixed rates. Results
    may differ from recursive series, particularly across leap seconds.
    The UTC clock angle has a one-second discontinuity at an insertion.
    Re-evaluating the interpolation grid can also introduce small steps.

    References
    ----------
    .. [1] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, section 7.1.2, Table 7.5 and Eq. 7.15.
       https://iers-conventions.obspm.fr/conventions_versions.php
    .. [2] Agnew, D. C. (2008). Hardisp.f yet again, section 1.
       https://iers-conventions.obspm.fr/content/supporting_material/chapter7/report_hardisp.pdf
    .. [3] IERS Conventions Center, Chapter 7 software, v1.3.0 package,
       HARDISP, ADMINT and TDFRPH (day length correction of April 2015).
       https://iers-conventions.obspm.fr/chapter7.php

    Examples
    --------
    Use synthetic radial loading with no horizontal response.

    >>> import numpy as np
    >>> from thegeodesy import u
    >>> from thegeodesy.earth import iers2010_ocean_loading
    >>> from thegeodesy.referencing import Epoch
    >>> a = np.zeros((3, 11))
    >>> a[0, 0] = 10
    >>> load = iers2010_ocean_loading(
    ...     Epoch.from_iso("2009-06-25", scale="utc"),
    ...     amplitudes=a * u.mm, lags=np.zeros_like(a) * u.deg,
    ...     waves="M2 S2 N2 K2 K1 O1 P1 Q1 Mf Mm Ssa".split(),
    ...     geocentre=False, already_applied=False)
    >>> load.xyz(0 * u.deg, 0 * u.deg).to("mm").magnitude.round(3).tolist()
    [5.41, 0.0, 0.0]
    """
    if already_applied is not False:
        raise ValueError("Confirm already_applied=False for ocean tidal loading")
    if type(geocentre) is not bool:
        raise ValueError("Declare whether the coefficients include geocentre motion")
    names = tuple(name.upper() for name in _labels(waves))
    if len(names) != len(_ANCHORS) or set(names) != set(_ANCHORS):
        raise ValueError("Supply each of the eleven BLQ waves once")
    with np.errstate(over="raise", invalid="raise", under="raise"):
        a = _values(amplitudes, u.m)
        lag = _values(lags, u.rad)
        if a.shape != (3, 11) or lag.shape != a.shape:
            raise ValueError("Expected (3, 11) amplitudes and lags in BLQ row order")
        if np.any(a < 0):
            raise ValueError("Supply non-negative amplitudes")
        order = [names.index(name) for name in _ANCHORS]
        coefficients = (a * np.exp(-1j * lag))[:, order]

    angles, rates = _loading_arguments(epochs)
    radial, west, south = _predict(coefficients, angles, rates)
    return OceanLoadingDisplacement(
        radial * u.m,
        west * u.m,
        south * u.m,
        epochs,
        a * u.m,
        lag * u.rad,
        names,
        geocentre,
    )
