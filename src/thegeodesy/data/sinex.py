"""Bounded inspection of gzip SINEX Cartesian solutions with lower covariance."""

import gzip
import io
import math

_MIB = 1024 * 1024


def _covariance(raw, order=2793):
    """Check each cell of the pinned JPL lower covariance triangle once."""
    # The fixed 3 January solution has 2,793 parameters. Track coverage
    # with one bit per cell, allowing rows to arrive in any order.
    coverage = [0] * order
    active = False
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        for line in iter(lambda: stream.readline(513), b""):
            if len(line) > 512 or stream.tell() > 160 * _MIB:
                raise ValueError("Expanded SINEX exceeds budget")
            if line.startswith(b"+SOLUTION/MATRIX_ESTIMATE L COVA"):
                active = True
            elif line.startswith(b"-SOLUTION/MATRIX_ESTIMATE"):
                active = False
            elif active and not line.startswith(b"*"):
                row, start, *values = line.split()
                i, j = int(row), int(start)
                if not (
                    1 <= len(values) <= 3
                    and 1 <= j <= j + len(values) - 1 <= i <= order
                ):
                    raise ValueError("Invalid lower triangle indices")
                mask = ((1 << len(values)) - 1) << (j - 1)
                if coverage[i - 1] & mask:
                    raise ValueError("Repeated covariance entry")
                coverage[i - 1] |= mask
                for token in values:
                    if not math.isfinite(float(token.replace(b"D", b"E"))):
                        raise ValueError("Invalid covariance")
    if active or any(bits != (1 << row) - 1 for row, bits in enumerate(coverage, 1)):
        raise ValueError("Incomplete JPL covariance")
    return order * (order + 1) // 2


def inspect_coordinates(raw, *, order, epoch):
    """Check a compressed SINEX coordinate solution in parameter order.

    Parameters
    ----------
    raw : bytes
        Gzip SINEX 2.02 with ordered STAX, STAY, STAZ triplets in metres.
    order : int
        Expected number of parameters, between 3 and 3000.
    epoch : str
        Required reference epoch in SINEX year, day and second notation.

    Returns
    -------
    dict
        Station and lower covariance entry counts and first X control
        (site, point, solution number, metres).

    Raises
    ------
    ValueError, OSError
        Invalid or unsupported solution. The diagonal in square metres
        must agree with the printed six-significant-digit standard
        deviations to half a unit of their final printed place.
    """
    if type(order) is not int or not 3 <= order <= 3000 or order % 3:
        raise ValueError("Expected complete station triplets")
    entries = _covariance(raw, order)
    estimates = []
    stations = set()
    block = None
    seen = set()
    ended = False
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        header = stream.readline(513).split()
        if (
            len(header) < 9
            or header[:2] != [b"%=SNX", b"2.02"]
            or int(header[8]) != order
        ):
            raise ValueError("Invalid solution header")
        for line in iter(lambda: stream.readline(513), b""):
            if len(line) > 512 or stream.tell() > 160 * _MIB or ended:
                raise ValueError("Unexpected solution length")
            if line.startswith(b"*"):
                continue
            if line.startswith(b"+"):
                block = line[1:].strip()
                if block in seen:
                    raise ValueError("Duplicate block")
                seen.add(block)
            elif line.startswith(b"-"):
                if block != line[1:].strip():
                    raise ValueError("Unmatched block")
                block = None
            elif line.strip() == b"%ENDSNX":
                ended = True
            elif block == b"SOLUTION/ESTIMATE":
                index, axis, site, point, number, stamp, unit, _, value, sd = (
                    line.split()
                )
                key = site.decode(), point.decode(), int(number)
                n = len(estimates)
                if (
                    n >= order
                    or int(index) != n + 1
                    or axis != (b"STAX", b"STAY", b"STAZ")[n % 3]
                    or unit != b"m"
                    or stamp.decode() != epoch
                    or not math.isfinite(float(value))
                    or not 0 < float(sd) < math.inf
                ):
                    raise ValueError("Invalid coordinate identity or units")
                if n % 3 == 0:
                    if key in stations:
                        raise ValueError("Duplicate station")
                    stations.add(key)
                elif estimates[-1][0] != key:
                    raise ValueError("Mixed station triplet")
                estimates.append((key, float(value), float(sd)))
            elif block == b"SOLUTION/MATRIX_ESTIMATE L COVA":
                row, column, *values = line.split()
                if len(estimates) != order:
                    raise ValueError("Missing parameters")
                if int(row) - int(column) == len(values) - 1:
                    sd = estimates[int(row) - 1][2]
                    tolerance = 0.5 * 10 ** (math.floor(math.log10(sd)) - 5)
                    if (
                        abs(math.sqrt(float(values[-1].replace(b"D", b"E"))) - sd)
                        > tolerance
                    ):
                        raise ValueError("Covariance diagonal differs from uncertainty")
    if not ended or block is not None or len(estimates) != order:
        raise ValueError("Incomplete solution")
    return dict(
        entries=entries,
        stations=len(stations),
        first=(*estimates[0][0], estimates[0][1]),
    )
