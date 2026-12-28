"""Bounded HTTPS observations, separate from the user's persistent cache."""

import re
from contextlib import contextmanager
from http.client import IncompleteRead
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ._datasets import TransferError
from ._retrieval import _pooch, _validate_url, fetch_snapshot


class _Redirect(HTTPRedirectHandler):
    def __init__(self, fixed):
        self.fixed = fixed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.fixed:
            raise PermissionError("Provider endpoint changed")
        _validate_url(newurl.partition("#")[0])
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url, *, project, fixed=False, method="GET", limit=None):
    _validate_url(url)
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": f"{project} source monitor/1.0 (+https://github.com/thegeodesy/{project.lower()})",
    }
    if limit is not None:
        headers["Range"] = f"bytes=0-{limit - 1}"
    request = Request(url, headers=headers, method=method)
    try:
        return build_opener(_Redirect(fixed)).open(request, timeout=20)
    except HTTPError as error:
        error.close()
        if error.code in (401, 403, 407, 451):
            raise PermissionError("Provider authentication required") from None
        raise


def _limit(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Expected a positive byte limit")
    return value


def metadata(url, *, project):
    """Return headers from a successful HTTPS HEAD request without reading data."""
    with _open(url, project=project, method="HEAD") as response:
        if response.status != 200:
            raise ValueError("Unexpected metadata response")
        return response.headers


def discover(url, *, project, max_bytes, complete=False):
    """Return final HTTPS URL and at most max_bytes of a discovery page.

    Set complete=True for a catalogue which must fit in the byte budget.
    An extra byte is read to detect overflow in that case.
    """
    _limit(max_bytes)
    with _open(url, project=project) as response:
        if response.status != 200:
            raise ValueError("Unexpected discovery response")
        final = response.geturl()
        _validate_url(final.partition("#")[0])
        raw = response.read(max_bytes + int(complete))
        if len(raw) > max_bytes:
            raise ValueError("Discovery page exceeds budget")
        return final, raw


def _reject_page(headers):
    media = headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    if media in ("text/html", "application/xhtml+xml"):
        raise PermissionError("Provider returned a web page instead of data")


def sample(url, *, project, max_bytes, size=None, fixed=False):
    """Read the first bytes of a registered HTTPS resource without caching.

    Parameters
    ----------
    url : str
        Public HTTPS source.
    project : str
        Project name for the request user agent.
    max_bytes : int
        Positive upper bound in bytes, including when Range is ignored.
    size : int, optional
        Expected total bytes. Require the corresponding prefix length.
    fixed : bool, optional
        Reject redirects when true. Otherwise permit HTTPS redirects.

    Returns
    -------
    bytes
        Checked prefix. A sample cannot establish full integrity.

    Raises
    ------
    ValueError, OSError
        Invalid origin, response framing, truncation or transport failure.
    """
    limit = _limit(max_bytes)
    if size is not None:
        limit = min(limit, _limit(size))
    try:
        with _open(url, project=project, fixed=fixed, limit=limit) as response:
            headers = response.headers
            if size is not None:
                _reject_page(headers)
            if headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Unexpected encoding")
            length = headers.get("Content-Length")
            expected = size
            if response.status == 206:
                match = re.fullmatch(
                    r"bytes 0-([0-9]+)/([0-9]+)", headers.get("Content-Range", "")
                )
                if not match:
                    raise ValueError("Unexpected range")
                end, total = map(int, match.groups())
                if (size is not None and total != size) or end + 1 != min(limit, total):
                    raise ValueError("Unexpected range")
                expected = end + 1
            elif response.status != 200:
                raise ValueError("Unexpected response status")
            if length is not None:
                if expected is not None and int(length) != expected:
                    raise ValueError("Unexpected content length")
                expected = int(length)
            raw = response.read(limit)
            if not raw or (expected is not None and len(raw) != min(limit, expected)):
                raise OSError("Incomplete sample")
            return raw
    except IncompleteRead:
        raise OSError("Interrupted transfer") from None


@contextmanager
def _quiet():
    # The monitoring CLI runs transfers serially. Never publish signed URLs
    # or a suggested digest from an unapproved rolling release.
    logger = _pooch().get_logger()
    disabled = logger.disabled
    try:
        logger.disabled = True
        yield
    finally:
        logger.disabled = disabled


def snapshot(url, *, max_bytes, sha256=None):
    """Read a disposable snapshot without logging URLs or suggested digests."""
    with _quiet():
        return fetch_snapshot(url, max_bytes=max_bytes, sha256=sha256)


def _transport(size):
    """Use Pooch with the exact HTTP framing of the registered provider files."""
    pooch = _pooch()

    def require_size(response, **kwargs):
        try:
            if response.status_code != 200:
                raise HTTPError(
                    response.url,
                    response.status_code,
                    "Provider response",
                    response.headers,
                    None,
                )
            headers = response.headers
            _reject_page(headers)
            if (
                headers.get("Content-Length") != str(size)
                or headers.get("Transfer-Encoding")
                or headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise ValueError("Unexpected provider file size or encoding")
        except Exception:
            response.close()
            raise

    return pooch.HTTPDownloader(
        timeout=45,
        chunk_size=65536,
        allow_redirects=False,
        headers={"Accept-Encoding": "identity"},
        hooks={"response": require_size},
    )


@contextmanager
def verified_file(entry):
    """Yield a fresh, verified DatasetFile path and remove it on context exit.

    Use for fixed endpoints declaring an exact unencoded Content-Length.
    Redirects and HTML are rejected. The caller's cache is never consulted.
    Integrity failures raise ValueError and transport failures raise OSError.
    """
    with TemporaryDirectory() as root:
        try:
            with _quiet():
                path = entry.fetch(root, downloader=_transport(entry.size))
        except TransferError as error:
            if isinstance(error.__cause__, (ValueError, OSError)):
                raise error.__cause__ from None
            raise
        yield path
