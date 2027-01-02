"""Desai's IERS ocean pole load deformation grid, CM correction applied."""

import gzip
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import ClassVar

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class OceanPoleGrid:
    """Read the IERS ocean pole tide displacement coefficients once for reuse.

    Parameters
    ----------
    path : str or pathlib.Path
        Local ``opoleloadcoefcmcor.txt`` or its gzip archive. The file is
        read at construction. Nothing is downloaded.

    Attributes
    ----------
    coefficients : numpy.ndarray
        Read-only complex, dimensionless array of shape (360, 720, 3).
        Latitude increases from -89.75 to 89.75 degrees, east longitude
        from 0.25 to 359.75 degrees, both in half-degree steps. The final
        axis gives radial, north and east components in that order.
    source_sha256 : str
        SHA-256 of the uncompressed ASCII file with LF line endings.

    Raises
    ------
    OSError, EOFError
        If the file cannot be read or the gzip stream is invalid.
    ValueError
        If the contents do not match the identified grid.

    Notes
    -----
    Use the 28 March 2006 table by S. Desai [1]_, referred to the
    instantaneous centre of mass including the ocean load. This grid
    supplies Eq. 7.29 in Chapter 7. Chapter 6 describes a different
    product for the geopotential.

    References
    ----------
    .. [1] IERS Conventions Centre. Chapter 7, additional material,
       ocean pole load tide deformation parameters (Desai, 2006).
       https://iers-conventions.obspm.fr/content/chapter7/additional_info/opoleloadcoefcmcor.txt.gz
    """

    path: InitVar[str | Path]
    coefficients: np.ndarray = field(init=False, repr=False)
    source_sha256: ClassVar[str] = (
        "3b1d099df46af0c4a7b5d3fd58db609e1b59579fc4329d29f1150b8cf1375e64"
    )

    def __post_init__(self, path):
        # Bound expansion even with CRLF on all 259,214 lines.
        limit = 24_106_409 + 259_214 + 1
        with Path(path).open("rb") as stream:
            if stream.peek(2).startswith(b"\x1f\x8b"):
                with gzip.GzipFile(fileobj=stream) as archive:
                    raw = archive.read(limit)
            else:
                raw = stream.read(limit)

        raw = raw.replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != self.source_sha256:
            raise ValueError("Expected Desai's CM-corrected opoleloadcoefcmcor.txt")

        # The digest fixes the header, row order and all column labels.
        table = np.loadtxt(BytesIO(raw), skiprows=14, usecols=range(2, 8))
        values = table[:, ::2] + 1j * table[:, 1::2]
        grid = np.frombuffer(values.tobytes(), dtype=complex).reshape(360, 720, 3)
        object.__setattr__(self, "coefficients", grid)
