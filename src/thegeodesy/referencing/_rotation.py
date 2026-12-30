"""Earth rotation from local daily observations."""

import erfa
import numpy as np

from ._epochs import Epoch
from ._orientation import EarthOrientation


def celestial_to_terrestrial(
    epochs: Epoch, *, ut1: EarthOrientation, pole: EarthOrientation
) -> np.ndarray:
    r"""Rotate GCRS column vectors into ITRS with IAU 2006/2000A.

    Parameters
    ----------
    epochs : Epoch
        Non-empty scalar or array convertible to UTC and TT.
    ut1, pole : EarthOrientation
        Local grids for UT1 and polar motion respectively.
        Both must bracket every UTC instant between daily midnights.

    Returns
    -------
    ndarray
        Dimensionless matrices of shape ``epochs.shape + (3, 3)``.

    Raises
    ------
    ValueError
        For invalid epochs, missing grids or incomplete coverage.

    Notes
    -----
    For a celestial vector :math:`r`, the terrestrial coordinates are
    :math:`W R_3(\mathrm{ERA}) Q r` [1]_. Here :math:`Q` is the celestial
    intermediate rotation at TT, ERA is the Earth rotation angle at UT1
    and :math:`W` applies polar motion. IERS x and y point along Greenwich
    and 90 degrees west respectively. Convert arcseconds to radians.
    Daily interpolation omits subdaily corrections. No observed celestial
    pole offsets (dX, dY) are applied.

    References
    ----------
    .. [1] NumFOCUS Foundation (2023). ERFA 2.0.1, eraC2t06a, notes 2-3.
       https://github.com/liberfa/erfa/blob/v2.0.1/src/c2t06a.c

    Examples
    --------
    Use synthetic final records for two midnights.

    >>> from thegeodesy.data import IERSTable
    >>> from thegeodesy.referencing import (
    ...     EarthOrientation, Epoch, celestial_to_terrestrial)
    >>> flags = ["B", "B"]
    >>> table = IERSTable("IERS B", "example", "0"*64, [59000, 59001],
    ...                   [0.1]*2, [0.2]*2, [-0.3]*2, flags, flags)
    >>> t = Epoch.from_mjd(59000.5, scale="utc")
    >>> celestial_to_terrestrial(t, ut1=EarthOrientation(table),
    ...     pole=EarthOrientation(table, component="pole")).shape
    (3, 3)
    """
    if not isinstance(epochs, Epoch) or not epochs.jd1.size:
        raise ValueError("Expected non-empty epochs")
    if not isinstance(ut1, EarthOrientation) or not isinstance(pole, EarthOrientation):
        raise ValueError("Supply local UT1 and pole grids")

    utc = epochs.to_scale("utc")
    rotation = ut1.rotation(utc)
    x, y = pole.pole(utc)
    tt = epochs.to_scale("tt")
    return erfa.c2t06a(
        tt.jd1, tt.jd2, rotation.jd1, rotation.jd2, x * erfa.DAS2R, y * erfa.DAS2R
    )
