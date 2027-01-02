"""Local atmospheric tidal loading grids with identified origins and clocks."""

import gzip
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np

_RP03 = "b4f63531f1e565a37c664884fc708e5c85ce6dee1a2fbcdfcaf118be75062a6a"
_VIENNA = "0b54049c98a28ad0116c2ae022dcc444fbce5dd666a486679a6584f4c7ad3940"


@dataclass(frozen=True, slots=True, eq=False)
class AtmosphericLoadingGrid:
    """Read S1 and S2 displacement coefficients from a local one-degree grid.

    Parameters
    ----------
    path : str or pathlib.Path
        Ray and Ponte ``s1_s2_def_ce.dat`` as archived by the University
        of Bern [1]_ or TU Wien ``s1_s2_s3_cm_noib_grid.dat`` [2]_.
        Plain text and gzip are supported. Nothing is downloaded.

    Attributes
    ----------
    coefficients : numpy.ndarray
        Read-only millimetres, shape (181, 360, 3, 4) for Ray and Ponte
        or (180, 360, 3, 4) for TU Wien. Latitude decreases from +90 to
        -90 degrees or +89.5 to -89.5 degrees. East longitude increases
        from 0 to 359 degrees or 0.5 to 359.5 degrees respectively.
        Rows give radial up, east and north. Columns give S1 cosine,
        S1 sine, S2 cosine and S2 sine. S3 is excluded.
    origin : {'CE', 'CM'}
        Centre of the solid Earth (Ray and Ponte) or centre of mass of
        the whole Earth including fluid loads (TU Wien).
    time_scale : {'ut1', 'utc'}
        Midnight for harmonic synthesis, UT1 following [3]_ for Ray and
        Ponte and UTC for the separate TU Wien pressure model [2]_.
    source_sha256 : str
        Digest of the uncompressed file with LF line endings.

    Raises
    ------
    OSError, EOFError
        If the file cannot be read or the gzip stream is invalid.
    ValueError
        If neither grid matches the file contents.

    Notes
    -----
    Use :class:`thegeodesy.earth.AtmosphericLoading` to sample a station.
    Both products assume a non-inverted barometer. The Ray and Ponte
    file uses Farrell elastic Green functions. Its 0 and 360 degree
    columns differ by up to 0.0008 mm. Keep the zero meridian once
    to make interpolation continuous across Greenwich.

    References
    ----------
    .. [1] Dach, R. et al. (eds, 2015). Bernese GNSS Software Version 5.2,
       section 24.3.17, Fig. 24.17. https://www.bernese.unibe.ch/docs/DOCU52.pdf
       https://www.aiub.unibe.ch/download/BSWUSER54/MODEL/s1_s2_def_ce.dat
    .. [2] TU Wien, VMF Data Server, Atmospheric Pressure Loading,
       grid-wise tidal coefficients. https://vmf.geo.tuwien.ac.at/products.html
       https://vmf.geo.tuwien.ac.at/APL_products/TIDAL/
    .. [3] Petit, G. and Luzum, B. (eds, 2010). IERS Conventions (2010),
       IERS Technical Note 36, section 7.1.3, pp. 112-114.
       https://iers-conventions.obspm.fr/conventions_versions.php
    """

    path: InitVar[str | Path]
    coefficients: np.ndarray = field(init=False, repr=False)
    origin: Literal["CE", "CM"] = field(init=False)
    time_scale: Literal["ut1", "utc"] = field(init=False)
    source_sha256: str = field(init=False)

    def __post_init__(self, path):
        # Cap decompression at the larger grid with CRLF plus one byte.
        limit = 11_793_600 + 64_800 + 1
        with Path(path).open("rb") as stream:
            if stream.peek(2).startswith(b"\x1f\x8b"):
                with gzip.GzipFile(fileobj=stream) as archive:
                    raw = archive.read(limit)
            else:
                raw = stream.read(limit)

        raw = raw.replace(b"\r\n", b"\n")
        digest = sha256(raw).hexdigest()
        if digest == _RP03:
            # Longitude outermost, then latitude. Source blocks are U, N, E.
            table = np.loadtxt(BytesIO(raw), skiprows=3, usecols=range(2, 14))
            nodes = table.reshape(361, 181, 3, 4)[:-1].swapaxes(0, 1)
            values = nodes[:, :, [0, 2, 1], :]
            origin, clock = "CE", "ut1"
        elif digest == _VIENNA:
            # Latitude outermost. Each U, E, N block also contains S3.
            table = np.loadtxt(BytesIO(raw), usecols=range(2, 20))
            values = table.reshape(180, 360, 3, 6)[..., :4]
            origin, clock = "CM", "utc"
        else:
            raise ValueError("Expected the Ray and Ponte CE or TU Wien CM grid")

        grid = np.frombuffer(values.tobytes(), dtype=float).reshape(values.shape)
        object.__setattr__(self, "coefficients", grid)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "time_scale", clock)
        object.__setattr__(self, "source_sha256", digest)
