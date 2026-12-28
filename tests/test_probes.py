"""Check strict file monitoring against offline HTTP responses."""

import io
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from thegeodesy.data.probes import _transport

URL = "https://example.org/file"


class TransferTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("pooch"), "Requires the fetch extra")
    def test_full_transfer_is_bounded(self):
        from tempfile import TemporaryDirectory

        import requests

        path = self.enterContext(TemporaryDirectory()) + "/payload"

        downloader = _transport(2048)

        for headers in (
            {},
            {"Content-Length": "2049"},
            {"Content-Length": "2048", "Transfer-Encoding": "chunked"},
            {"Content-Length": "2048", "Content-Encoding": "gzip"},
        ):
            response = requests.Response()
            response.status_code = 200
            response.raw = io.BytesIO()
            response.headers.update(headers)
            with (
                patch("requests.adapters.HTTPAdapter.send", return_value=response),
                self.assertRaises(ValueError),
            ):
                downloader(URL, path, None)
            self.assertTrue(response.raw.closed)

    @unittest.skipUnless(find_spec("pooch"), "Requires the fetch extra")
    def test_login_page_cannot_be_treated_as_an_archive(self):
        from tempfile import TemporaryDirectory

        import requests

        path = self.enterContext(TemporaryDirectory()) + "/payload"

        response = requests.Response()
        response.raw = io.BytesIO()
        response.status_code = 200
        response.headers.update(
            {"Content-Length": "2048", "Content-Type": "text/html; charset=utf-8"}
        )
        with (
            patch("requests.adapters.HTTPAdapter.send", return_value=response),
            self.assertRaises(PermissionError),
        ):
            _transport(2048)(URL, path, None)
        self.assertTrue(response.raw.closed)


def test_access_page_precedes_size_failure():
    import pytest

    from thegeodesy.data import probes

    page = io.BytesIO(b"login")
    page.status = 200
    page.headers = {"Content-Type": "text/html; charset=utf-8", "Content-Length": "5"}
    with (
        patch("urllib.request.OpenerDirector.open", return_value=page),
        pytest.raises(PermissionError),
    ):
        probes.sample(URL, project="fixture", max_bytes=512, size=4096)
    assert page.closed


def test_reject_redirects_and_invalid_requests_before_transport():
    import pytest

    from thegeodesy.data import probes

    with patch("urllib.request.OpenerDirector.open") as send:
        for url, limit in [
            ("http://example.org/file", 1),
            ("https://user:pass@example.org", 1),
            (URL, 0),
            (URL, True),
        ]:
            with pytest.raises(ValueError):
                probes.sample(url, project="fixture", max_bytes=limit)
        send.assert_not_called()

    with pytest.raises(PermissionError):
        probes._Redirect(True).redirect_request(None, None, 302, "", {}, URL)
    with pytest.raises(ValueError):
        probes._Redirect(False).redirect_request(
            None, None, 302, "", {}, "http://example.org/file"
        )


def test_discovery_limit_and_metadata():
    import pytest

    from thegeodesy.data import probes

    def response():
        page = io.BytesIO(b"123456")
        page.status = 200
        page.headers = {"Content-Length": "6"}
        page.geturl = lambda: URL + "#section"
        return page

    with patch(
        "urllib.request.OpenerDirector.open",
        side_effect=[response(), response(), response()],
    ) as send:
        assert probes.discover(URL, project="fixture", max_bytes=5) == (
            URL + "#section",
            b"12345",
        )
        with pytest.raises(ValueError):
            probes.discover(URL, project="fixture", max_bytes=5, complete=True)
        assert probes.metadata(URL, project="fixture")["Content-Length"] == "6"
        assert send.call_args.args[0].method == "HEAD"


def test_standard_transfer_stops_at_size_limit(tmp_path):
    import pytest

    from thegeodesy.data import DatasetFile, TransferError

    pytest.importorskip("pooch")
    requests = pytest.importorskip("requests")
    item = DatasetFile("sample", "v1", "local", 2, "0" * 64, URL)
    for status, headers, data, exception in (
        (200, {}, b"abc", ValueError),
        (200, {"Content-Length": "1000000"}, b"", ValueError),
        (302, {"Location": "http://example.org/downgrade"}, b"", ValueError),
        (403, {}, b"", PermissionError),
    ):
        response = requests.Response()
        response.raw = io.BytesIO(data)
        response.status_code = status
        response.url = URL
        response.headers.update(headers)
        with (
            patch("requests.adapters.HTTPAdapter.send", return_value=response) as send,
            pytest.raises(TransferError) as failure,
        ):
            item.fetch(tmp_path)
        assert isinstance(failure.value.__cause__, exception)
        assert send.call_count == 1 and not list(tmp_path.iterdir())


def test_controlled_sinex_triplet():
    import gzip

    import pytest

    from thegeodesy.data.sinex import inspect_coordinates

    data = b"""%=SNX 2.02 JPL 22:334:32512 JPL 00:000:00000 00:000:00000 C 00003 2 S
+SOLUTION/ESTIMATE
1 STAX 7203 A 2 20:003:43200 m 2 4000000 1.00000e-03
2 STAY 7203 A 2 20:003:43200 m 2 3000000 1.00000e-03
3 STAZ 7203 A 2 20:003:43200 m 2 2000000 1.00000e-03
-SOLUTION/ESTIMATE
+SOLUTION/MATRIX_ESTIMATE L COVA
1 1 1e-6
2 1 0 1e-6
3 1 0 0 1e-6
-SOLUTION/MATRIX_ESTIMATE L COVA
%ENDSNX
"""

    def read(raw):
        return inspect_coordinates(gzip.compress(raw), order=3, epoch="20:003:43200")

    assert read(data)["entries"] == 6
    for wrong in (
        data.replace(b"STAY", b"STAX"),
        data.replace(b"STAZ 7203", b"STAZ 7103"),
        data.replace(b"1 1 1e-6", b"1 1 2e-6"),
        data.replace(b" m ", b" mm "),
        data[:-10],
    ):
        with pytest.raises(ValueError):
            read(wrong)
