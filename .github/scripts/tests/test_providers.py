"""Exercise the public readers and monitor without contacting providers."""

import gzip
import io
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import providers

from thegeodesy.data.sinex import _covariance


def _bulletin(ut1_end=2):
    records = []
    for i in range(34):
        day = date(2000, 1, 1) + timedelta(days=i)
        pole = "I" if i < 3 else "P"
        ut1 = "I" if i < ut1_end else "P"
        x, y, u = (
            (0.043301, 0.377867, 0.3554779)
            if i == 0
            else (0.043541, 0.377638, 0.3546013)
        )
        records.append(
            f"{day:%y%m%d} {51544 + i:8.2f} {pole} {x:9.6f}{0.001:9.6f} {y:9.6f}{0.002:9.6f}  {ut1}{u:10.7f}"
        )
    return "\n".join(records).encode()


_C04 = b"""# IERS 20 C04
2000   1   1   0  51544.00    0.043261    0.377991   0.3554724
2000   1   2   0  51545.00    0.043502    0.377750   0.3546007
"""


def _short_series(key, raw, today):
    with patch.dict(providers._CONTROL, {key: (51544, *providers._CONTROL[key][1:])}):
        return providers._orientation(key, providers.inventory()[key], raw, today)


def test_rapid_lags_and_horizon():
    stamp = date(2000, 1, 4)
    metrics, fresh = _short_series("finals2000A", _bulletin(), stamp)
    assert fresh
    assert metrics["pole_lag_days"] == 1
    assert metrics["ut1_lag_days"] == 2
    assert metrics["prediction_days"] == 30
    assert not _short_series("finals2000A", _bulletin(), stamp + timedelta(days=1))[1]


def test_final_lag():
    stamp = date(2000, 2, 13)
    metrics, fresh = _short_series("20-C04", _C04, stamp)
    assert fresh and metrics["final_lag_days"] == 42
    assert not _short_series("20-C04", _C04, stamp + timedelta(days=1))[1]


def test_inconsistent_controls():
    import pytest

    with pytest.raises(ValueError, match="noon"):
        _short_series(
            "20-C04", _C04.replace(b"0.3546007", b"0.3546006"), date(2000, 1, 3)
        )
    with pytest.raises(ValueError, match="polar motion"):
        _short_series(
            "20-C04", _C04.replace(b"0.043261", b"0.043262"), date(2000, 1, 3)
        )
    with pytest.raises(RuntimeError, match="orientation"):
        _short_series(
            "finals2000A", _bulletin().replace(b" I ", b" ? "), date(2000, 1, 3)
        )


def test_frames_discovery_only():
    keys = {
        "IGS-daily",
        "IGS-cumulative",
        "EUREF",
        "ILRS",
        "IVS",
        "IDS",
        "ITRF2020",
        "DTRF2020",
        "JTRF2020",
    }
    assert set(providers.inventory()) == keys | {
        "finals2000A",
        "20-C04",
        "JTRF2020-SINEX",
    }
    for key in keys - {"ILRS"}:
        with patch.object(
            providers, "_transfer", return_value=providers._DISCOVERY[key][-1]
        ):
            result = providers.probe(key, "monthly")
            assert result["metrics"]["discovery_only"]
            assert set(result["levels"]) == {"L1", "L2"}


def test_no_partial_integrity():
    import pytest

    raw = gzip.compress(b"%=SNX 2.02 JPL")
    with patch.object(providers, "_transfer", return_value=raw):
        assert "L3" not in providers.probe("JTRF2020-SINEX", "weekly")["levels"]
        with pytest.raises(ValueError, match="changed"):
            providers.probe("JTRF2020-SINEX", "candidate")
    with pytest.raises(ValueError, match="Incomplete"):
        _covariance(raw)


def test_transfer_limits():
    import pytest

    source = providers.inventory()["20-C04"]
    for status, content, length, exception in [
        (200, b"<input type='password'>", None, PermissionError),
        (206, b"sample", None, ValueError),
        (200, b"partial", "123", ValueError),
        (200, b"huge", "100000000", ValueError),
        (200, b"", None, ValueError),
    ]:
        import requests

        response = requests.Response()
        response.status_code = status
        response.raw = io.BytesIO(content)
        if length:
            response.headers["Content-Length"] = length
        with (
            patch("requests.adapters.HTTPAdapter.send", return_value=response),
            patch(
                "thegeodesy.data.probes.build_opener",
                side_effect=AssertionError("Unexpected prefix check"),
            ),
            pytest.raises(exception),
        ):
            providers._transfer(source, False)


def test_complete_transfers_use_shared_snapshots():
    from unittest.mock import call

    inventory = providers.inventory()
    with patch(
        "thegeodesy.data.probes.fetch_snapshot", return_value=b"sample"
    ) as fetch:
        for key in ("finals2000A", "20-C04", "JTRF2020-SINEX", "ILRS"):
            source = inventory[key]
            providers._transfer(source, False)
            assert fetch.call_args == call(
                source["url"],
                max_bytes=source["budget_bytes"],
                sha256=source.get("sha256"),
            )
        assert fetch.call_count == 4


def test_rolling_edition_requires_explicit_review():
    from hashlib import sha256

    key = "20-C04"
    with (
        patch.object(providers, "_transfer", return_value=_C04),
        patch.object(providers, "datetime") as clock,
        patch.dict(providers._CONTROL, {key: (51544, *providers._CONTROL[key][1:])}),
    ):
        clock.now.return_value.date.return_value = date(2000, 2, 13)
        result = providers.probe(key, "candidate")
        assert result["levels"]["L3"] == "unverified"
        assert result["levels"]["L4"] == result["levels"]["L5"] == "passed"
        assert result["freshness"] == "fresh"
        with patch.dict(providers._REVIEWED, {key: (sha256(_C04).hexdigest(),)}):
            clock.now.return_value.date.return_value = date(2000, 2, 14)
            stale = providers.probe(key, "candidate")
            assert stale["levels"]["L3"] == "passed"
            assert stale["freshness"] == "stale"


def test_bounded_discovery_and_unknown_selection():
    import pytest

    reply = io.BytesIO(b"EPN" + b" " * (256 * 1024))
    reply.status = 206
    reply.headers = {"Content-Range": "bytes 0-262143/300000"}
    opener = Mock()
    opener.open.return_value = reply
    with patch("thegeodesy.data.probes.build_opener", return_value=opener):
        with pytest.raises(KeyError):
            providers.probe("unknown", "daily")
        opener.open.assert_not_called()
        result = providers.probe("EUREF", "daily")
        assert result["metrics"]["bytes"] == 256 * 1024
        assert opener.open.call_args.args[0].headers["Range"] == "bytes=0-262143"


def test_sinex_lower_triangle_requires_every_coordinate_once():
    import pytest

    def solution(rows):
        raw = (
            b"%=SNX 2.02 JPL\n+SOLUTION/MATRIX_ESTIMATE L COVA\n"
            + rows
            + b"-SOLUTION/MATRIX_ESTIMATE L COVA\n%ENDSNX\n"
        )
        return gzip.compress(raw)

    valid = b" 2 1 0.2D-6 1.0D-6\n 1 1 2.0D-6\n"
    assert _covariance(solution(valid), order=2) == 3
    for rows in (
        b" 2 1 1.0 2.0\n 2 1 3.0\n",
        b" 1 1 1.0 2.0\n 2 1 3.0\n",
        b" 1 1 1.0\n 2 1 NaN 1.0\n",
        b" 1 1 1.0\n 2 2 2.0\n",
    ):
        with pytest.raises(ValueError):
            _covariance(solution(rows), order=2)


def test_ign_solution_identity_and_completeness():
    import pytest

    header = b"%=SNX 2.02 IGN\n+SOLUTION/ESTIMATE\n"
    xyz = b"1 STAX 7894 A\n2 STAY 7894 A\n3 STAZ 7894 A\n"
    sample = header + xyz * 374 + b"-SOLUTION/ESTIMATE\n%ENDSNX\n"
    with patch.object(providers, "_transfer", return_value=sample):
        assert providers.probe("ILRS", "daily")["metrics"]["parameters"] == 1122
    for invalid in (
        sample[:-10],
        sample.replace(b"7894", b"1234"),
        sample.replace(xyz, b"", 1),
    ):
        with (
            patch.object(providers, "_transfer", return_value=invalid),
            pytest.raises(RuntimeError),
        ):
            providers.probe("ILRS", "daily")
    with (
        patch.object(providers, "_transfer", return_value=b"ITRF2020 is closed"),
        pytest.raises(RuntimeError),
    ):
        providers.probe("ITRF2020", "daily")
