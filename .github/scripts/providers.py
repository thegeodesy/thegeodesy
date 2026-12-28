"""Scheduled Earth orientation and terrestrial frame checks on public data."""

import gzip
import io
import math
import re
import zlib
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, Request, build_opener

PROJECT = "thegeodesy"

_MJD_ZERO = date(1858, 11, 17)
_MIB = 1024 * 1024
_A = "finals2000A"
_B = "20-C04"
_JPL = "JTRF2020-SINEX"
_COVARIANCE = "83ff6f118c6b2d7e2d2658c00d98819a676d11daa3f56823e998f72d9c31c635"
# Only add independently reviewed full-file digests, never a probe result.
_REVIEWED = {_A: (), _B: ()}
# Independent transcription at MJD 51544 (0 h UTC, 1 Jan 2000), from
# finals2000A.all and the ITRF2020 0 h 20 C04 series respectively.
# Compare exactly at published precision (arcsec, arcsec, seconds).
_CONTROL = {
    _A: (41684, 0.043301, 0.377867, 0.3554779),
    _B: (37665, 0.043261, 0.377991, 0.3554724),
}
# Monitor the solution reports separately from the underlying SINEX files.
_DISCOVERY = {
    "IGS-daily": (
        "IGS",
        "week 2433",
        "https://lists.igs.org/pipermail/igsreport/2026-September/031123.html",
        b"2433",
    ),
    "IGS-cumulative": (
        "IGS",
        "week 2401",
        "https://lists.igs.org/pipermail/igsreport/2026-January/030794.html",
        b"2401",
    ),
    "EUREF": (
        "EPN",
        "multi-year solutions",
        "https://epncb.oma.be/_productsservices/coordinates/index.php",
        b"EPN",
    ),
    "ILRS": (
        "IGN",
        "ITRF2020 ILRS terrestrial solution",
        "https://itrf.ign.fr/pub/itrf2020/ITRF2020-ILRS-TRF.SSC",
        b"%=SNX 2.02 IGN",
    ),
    "IVS": (
        "IVS",
        "ITRF2020 contribution",
        "https://dtrf.dgfi.tum.de/media/filer_public/2f/5e/2f5eb074-d581-4ef0-9552-3f13b479d3bb/ivs_contribution-to-itrf2020.pdf",
        b"%PDF-",
    ),
    "IDS": (
        "IDS",
        "IDS 16",
        "https://ids-doris.cls.fr/data-products/tables-of-data-products/product-ids16-contribution-to-itrf2020.html",
        b"DORIS",
    ),
    "ITRF2020": (
        "IGN",
        "ITRF2020",
        "https://itrf.ign.fr/pub/itrf2020/",
        b'href="ITRF2020-TRF.SNX.gz"',
    ),
    "DTRF2020": (
        "DGFI",
        "DTRF2020",
        "https://dtrf.dgfi.tum.de/en/dtrf2020/dtrf2020-release/",
        b"DTRF2020",
    ),
    "JTRF2020": (
        "JPL",
        "JTRF2020",
        "https://sideshow.jpl.nasa.gov/pub/JPL_SREF_Products/JTRF2020/FULL/2020/",
        b"2020-01-03-noon_jtrf2020.snx.gz",
    ),
}


def inventory():
    """List fixed endpoints with operational limits for this monitor."""
    sources = {
        key: dict(
            provider=provider,
            edition=edition,
            url=url,
            capability="discovery",
            budget=256 * 1024,
        )
        for key, (provider, edition, url, _) in _DISCOVERY.items()
    }
    # Allow a week plus three days' grace for rapid observations and a
    # six-week final lag. Retain at least a month of usable predictions.
    sources[_A] = dict(
        provider="USNO",
        edition="finals2000A.all",
        url="https://maia.usno.navy.mil/ser7/finals2000A.all",
        capability="rapid",
        budget=8 * _MIB,
        maximum_lag_days=10,
        minimum_prediction_days=30,
        approved_sha256=_REVIEWED[_A],
    )
    sources[_B] = dict(
        provider="IERS",
        edition="20 C04 0h UTC",
        url="https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now",
        capability="final",
        budget=8 * _MIB,
        maximum_lag_days=42,
        approved_sha256=_REVIEWED[_B],
    )
    sources[_JPL] = dict(
        provider="JPL",
        edition="JTRF2020 2020-01-03 noon",
        url=_DISCOVERY["JTRF2020"][2] + "2020-01-03-noon_jtrf2020.snx.gz",
        capability="covariance",
        budget=64 * _MIB,
        sha256=_COVARIANCE,
    )
    return {key: dict(access="public", **value) for key, value in sources.items()}


class _FixedEndpoint(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise PermissionError("Provider endpoint changed")


def _transfer(source, sample):
    if sample:
        raw = _probe_prefix(source)
    else:
        import pooch

        from thegeodesy.data import fetch_snapshot

        # Keep Pooch's temporary paths and first-download hash advice out
        # of the scheduled report. Approval is independent of this run.
        logger = pooch.get_logger()
        disabled = logger.disabled
        try:
            logger.disabled = True
            raw = fetch_snapshot(
                source["url"], max_bytes=source["budget"], sha256=source.get("sha256")
            )
        finally:
            logger.disabled = disabled
    if re.search(rb"""type\s*=\s*["']?password\b""", raw[: 256 * 1024], re.I):
        raise PermissionError("Login form returned")
    return raw


def _probe_prefix(source):
    limit = source["budget"]
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "thegeodesy source monitor/1.0 (+https://github.com/thegeodesy/thegeodesy)",
    }
    limit = min(limit, 256 * 1024)
    headers["Range"] = f"bytes=0-{limit - 1}"
    request = Request(source["url"], headers=headers)
    try:
        with build_opener(_FixedEndpoint()).open(request, timeout=20) as response:
            if response.status == 206:
                if not response.headers.get("Content-Range", "").startswith("bytes 0-"):
                    raise ValueError("Unexpected partial response")
            elif response.status != 200:
                raise ValueError("Unexpected response status")
            length = response.headers.get("Content-Length")
            raw = response.read(limit)
            if (
                not raw
                or len(raw) > limit
                or (length and len(raw) != min(int(length), limit))
            ):
                raise ValueError("Unexpected transfer size")
    except IncompleteRead:
        raise OSError("Interrupted transfer") from None
    return raw


def _noon_control(key, table):
    """Check the installed interpolator at 12 h UTC, 1 January 2000."""
    from thegeodesy.data import IERSTable
    from thegeodesy.referencing import EarthOrientation, Epoch

    # Midnight averages from 1 and 2 January in the same two IERS series.
    # TT - UTC = 32.184 s + 32 s. Allow 1e-12 arcsec or seconds for
    # binary64 arithmetic, well below one published decimal increment.
    if key == _A:
        # Supply the two preceding C04 midnights as the final grid so that
        # both interpolation endpoints must come from the rapid series.
        records = (
            (51542, 51543),
            (0.042516, 0.042886),
            (0.378580, 0.378331),
            (0.3575936, 0.3564742),
        )
        final = IERSTable(
            "IERS B",
            "20 C04 control",
            sha256(repr(records).encode()).hexdigest(),
            *records,
            ["B", "B"],
            ["B", "B"],
        )
        grid = EarthOrientation(final, table, policy="rapid")
        pole = EarthOrientation(final, table, policy="rapid", component="pole")
        expected = (0.043421, 0.3777525, 64.184 - 0.3550396)
    else:
        grid = EarthOrientation(table)
        pole = EarthOrientation(table, component="pole")
        expected = (0.0433815, 0.3778705, 64.184 - 0.35503655)
    epoch = Epoch.from_mjd(51544.5, scale="utc")
    actual = (*pole.pole(epoch), grid.rotation(epoch).tt_minus_ut1)
    if not all(
        math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
        for x, y in zip(actual, expected, strict=True)
    ):
        raise ValueError("Inconsistent noon pole or TT minus UT1")


def _orientation(key, source, raw, today):
    from thegeodesy.data import read_iers_a, read_iers_b

    reader = read_iers_a if key == _A else read_iers_b
    if raw.lstrip().startswith(b"<"):
        raise PermissionError("Expected data, received a web page")
    if key == _B and b"20 C04" not in raw[:1024]:
        raise ValueError("Unexpected C04 series")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "observations"
        path.write_bytes(raw)
        try:
            table = reader(path, version=source["edition"])
        except ValueError as exc:
            raise RuntimeError("Unexpected orientation records") from exc
    start, *control = _CONTROL[key]
    index = 51544 - start
    if table.mjd[0] != start or index >= len(table.mjd):
        raise ValueError("Incomplete series")
    if any(
        col[index] != value or abs(col).max() > 1
        for col, value in zip((table.x, table.y, table.ut1_utc), control, strict=True)
    ):
        raise ValueError("Unexpected polar motion or UT1 minus UTC")
    _noon_control(key, table)
    latest = _MJD_ZERO + timedelta(days=int(table.mjd[-1]))
    metrics = {"records": len(table.mjd), "latest_epoch": latest.isoformat()}
    if key == _A:
        for name, flags in (("pole", table.pole_flags), ("ut1", table.ut1_flags)):
            if flags[index] != "I":
                raise ValueError("Missing observed control")
            observed = _MJD_ZERO + timedelta(days=int(table.mjd[flags == "I"][-1]))
            metrics[name + "_lag_days"] = (today - observed).days
            metrics[name + "_observed"] = observed.isoformat()
        metrics["prediction_days"] = (latest - today).days
        fresh = metrics["prediction_days"] >= source["minimum_prediction_days"] and all(
            0 <= metrics[k] <= source["maximum_lag_days"]
            for k in ("pole_lag_days", "ut1_lag_days")
        )
    else:
        metrics["final_lag_days"] = (today - latest).days
        fresh = 0 <= metrics["final_lag_days"] <= source["maximum_lag_days"]
    return metrics, fresh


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


def probe(key, mode):
    """Check one registered source without consulting an existing user cache."""
    source = inventory()[key]
    full = mode in {"monthly", "candidate"}
    sample = (key in _DISCOVERY and key != "ILRS") or (key == _JPL and not full)
    raw = _transfer(source, sample)
    levels = {"L1": "passed", "L2": "passed"}
    metrics = {"bytes": len(raw)}
    result = {"levels": levels, "metrics": metrics}
    if key in _DISCOVERY:
        marker = _DISCOVERY[key][-1]
        if marker.lower() not in raw.lower():
            raise RuntimeError("Solution reference missing")
        if key == "ILRS":
            # The IGN archive publishes this as SSC with SINEX records.
            # Reject other techniques and truncated coordinate blocks.
            if not raw.startswith(marker) or not raw.rstrip().endswith(b"%ENDSNX"):
                raise RuntimeError("Incomplete ILRS solution")
            estimates = raw.partition(b"+SOLUTION/ESTIMATE")[2]
            rows, end, _ = estimates.partition(b"-SOLUTION/ESTIMATE")
            fields = [
                line.split()
                for line in rows.splitlines()
                if line.strip() and not line.startswith(b"*")
            ]
            if (
                not end
                or len(fields) != 1122
                or [r[1:4] for r in fields[:3]]
                != [[axis, b"7894", b"A"] for axis in (b"STAX", b"STAY", b"STAZ")]
            ):
                raise RuntimeError("Unexpected ILRS coordinate inventory")
            metrics["parameters"] = len(fields)
        metrics["discovery_only"] = True
    elif key == _JPL:
        if sample:
            try:
                prefix = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw, 80)
            except zlib.error as exc:
                raise RuntimeError("Unexpected SINEX compression") from exc
            if not prefix.startswith(b"%=SNX"):
                raise RuntimeError("Missing SINEX header")
        else:
            if sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError("JPL solution changed")
            metrics["sha256"] = source["sha256"]
            levels["L3"] = "passed"
            metrics["covariance_entries"] = _covariance(raw)
            # Reading the covariance block alone does not validate a full solution.
            levels["L4"] = "partial"
    else:
        observations, fresh = _orientation(key, source, raw, datetime.now(UTC).date())
        metrics.update(observations, sha256=sha256(raw).hexdigest())
        result["freshness"] = "fresh" if fresh else "stale"
        # A new rolling edition awaits separate approval, even if controls match.
        trusted = metrics["sha256"] in source["approved_sha256"]
        levels.update(
            L3="passed" if trusted else "unverified", L4="passed", L5="passed"
        )
    return result
