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
        import pooch
        import requests

        downloader = _transport(2048)
        self.assertIsInstance(downloader, pooch.HTTPDownloader)
        self.assertFalse(downloader.kwargs["allow_redirects"])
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
                downloader(URL, io.BytesIO(), None)
            self.assertTrue(response.raw.closed)

    @unittest.skipUnless(find_spec("pooch"), "Requires the fetch extra")
    def test_login_page_cannot_be_treated_as_an_archive(self):
        import requests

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
            _transport(2048)(URL, io.BytesIO(), None)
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
