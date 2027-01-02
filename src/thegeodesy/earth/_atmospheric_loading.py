"""Bilinear sampling of atmospheric tidal displacement, with periodic longitude."""

from dataclasses import InitVar, dataclass, field
from typing import Literal

import numpy as np

from thegeodesy import u
from thegeodesy.data import AtmosphericLoadingGrid
from thegeodesy.gravity._normal import _values


@dataclass(frozen=True, slots=True, eq=False)
class AtmosphericLoading:
    """Interpolate S1 and S2 at one station in the grid's original frame.

    Parameters
    ----------
    grid : AtmosphericLoadingGrid
        Ray and Ponte CE or TU Wien CM grid.
    latitude, longitude : pint.Quantity
        Scalar geographic angles for the grid lookup. Give east longitude
        in any turn and latitude within the grid, at most 90 degrees in
        absolute value for Ray and Ponte or 89.5 degrees for TU Wien.
        Use the geographic coordinates of the station in the product,
        e.g. the ellipsoidal coordinates in TU Wien station files.

    Attributes
    ----------
    coefficients : pint.Quantity
        Native (3, 4) lengths in millimetres, radial up, east, north by
        S1 cosine, S1 sine, S2 cosine, S2 sine.
    latitude, longitude : pint.Quantity
        Lookup coordinates in degrees, with east longitude in [0, 360).
    origin : {'CE', 'CM'}
        Centre of the solid Earth or centre of mass of the whole Earth.
    time_scale : {'ut1', 'utc'}
        Time scale of the midnight phase reference.
    source_sha256 : str
        Digest from the input grid.

    Raises
    ------
    TypeError, ValueError
        For an unidentified grid, invalid angular coordinates or latitude
        outside the grid.

    Notes
    -----
    Interpolate each signed coefficient bilinearly [1]_. The TU Wien
    grid [2]_ crosses Greenwich from 359.5 to 0.5 degrees. Wrapping
    longitude before interpolation can give different results from the
    published station lists, particularly west of Greenwich.

    Pass this object as ``atmospheric_loading`` to
    :func:`iers2010_station_displacement` for the same marker. Its XYZ
    position defines the geocentric axes for rotation independently of
    the geographic angles used here. The CE grid requires an explicit
    translation when forming a CM displacement.

    References
    ----------
    .. [1] Dach, R. et al. (eds, 2015). Bernese GNSS Software Version 5.2,
       section 24.3.17. https://www.bernese.unibe.ch/docs/DOCU52.pdf
    .. [2] TU Wien, VMF Data Server. Atmospheric Pressure Loading.
       https://vmf.geo.tuwien.ac.at/products.html

    Examples
    --------
    With the TU Wien file in the current directory, sample a station
    west of Greenwich and retain its phase reference for synthesis.

    .. code-block:: python

        from thegeodesy import u
        from thegeodesy.data import AtmosphericLoadingGrid
        from thegeodesy.earth import AtmosphericLoading

        grid = AtmosphericLoadingGrid("s1_s2_s3_cm_noib_grid.dat")
        air = AtmosphericLoading(grid, 64.1388 * u.deg, -21.9555 * u.deg)
        assert air.origin == "CM" and air.time_scale == "utc"
        assert air.coefficients.shape == (3, 4)
    """

    grid: InitVar[AtmosphericLoadingGrid]
    latitude: u.Quantity
    longitude: u.Quantity
    origin: Literal["CE", "CM"] = field(init=False)
    time_scale: Literal["ut1", "utc"] = field(init=False)
    source_sha256: str = field(init=False)
    _mm: np.ndarray = field(init=False, repr=False)

    def __post_init__(self, grid):
        if not isinstance(grid, AtmosphericLoadingGrid):
            raise TypeError("Supply an AtmosphericLoadingGrid")
        lat = _values(self.latitude, u.deg)
        lon = _values(self.longitude, u.deg)
        if lat.ndim or lon.ndim:
            raise ValueError("Supply scalar station angles")
        nodes = grid.coefficients
        limit = (nodes.shape[0] - 1) / 2
        # Converting an endpoint from milliradians can round it outwards.
        bound = (limit * u.deg).m_as(self.latitude.units)
        if abs(float(self.latitude.magnitude)) > bound:
            raise ValueError("Latitude outside the atmospheric loading grid")
        lat = np.clip(lat, -limit, limit)

        # Both grids span 360 degrees. Zero lies between two TU Wien nodes.
        lon = float(lon) % 360
        if lon == 360:  # Rounding a tiny negative angle.
            lon = 0.0
        x = lon - (90 - limit)
        y = limit - float(lat)
        j, i = int(np.floor(x)), min(int(y), nodes.shape[0] - 2)
        dx, dy = x - j, y - i
        west, east = j % 360, (j + 1) % 360
        pair = (1 - dx) * nodes[i : i + 2, west] + dx * nodes[i : i + 2, east]
        mm = (1 - dy) * pair[0] + dy * pair[1]

        object.__setattr__(self, "latitude", float(lat) * u.deg)
        object.__setattr__(self, "longitude", lon * u.deg)
        object.__setattr__(self, "origin", grid.origin)
        object.__setattr__(self, "time_scale", grid.time_scale)
        object.__setattr__(self, "source_sha256", grid.source_sha256)
        object.__setattr__(self, "_mm", mm)

    @property
    def coefficients(self) -> u.Quantity:
        """Return a copy of the native station coefficients in millimetres."""
        return self._mm.copy() * u.mm
