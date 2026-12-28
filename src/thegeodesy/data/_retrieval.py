"""Explicit Pooch transfers for pinned inputs and disposable observations."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


def _text(value):
    return (
        isinstance(value, str)
        and bool(value)
        and value.strip() == value
        and value.isprintable()
    )


def _validate_digest(digest):
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Expected a SHA-256 digest")


def _validate_url(url):
    if not _text(url):
        raise ValueError("Expected a public HTTPS source")
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.port == 0
        or parts.fragment
        or any(c.isspace() for c in url)
    ):
        raise ValueError("Expected a public HTTPS source without credentials")


def _pooch():
    try:
        import pooch
    except ImportError as exc:
        raise ImportError("Install thegeodesy[fetch] for downloads") from exc
    return pooch


class _LimitedOutput:
    """Limit the bytes written even if the server omits a content length."""

    def __init__(self, stream, limit):
        self.stream = stream
        self.limit = limit

    def write(self, chunk):
        if self.stream.tell() + len(chunk) > self.limit:
            raise ValueError("Transfer exceeds byte limit")
        return self.stream.write(chunk)

    def flush(self):
        self.stream.flush()


def _bounded(limit, *, exact=False, strict=False, redirects=False, progress=False):
    """Stream at most limit decoded bytes, including for chunked responses."""

    def transfer(url, output, registry):
        length = None

        def check(response, **kwargs):
            nonlocal length
            try:
                if response.status_code in (401, 403, 407, 451):
                    raise PermissionError("Provider authentication required")
                if 300 <= response.status_code < 400:
                    if not redirects:
                        raise PermissionError("Provider endpoint changed")
                    from urllib.parse import urljoin

                    target = response.headers.get("Location")
                    if not target:
                        raise ValueError("Missing redirect target")
                    _validate_url(urljoin(response.url, target))
                    return
                if response.status_code in (408, 429) or response.status_code >= 500:
                    error = OSError("Provider temporarily unavailable")
                    error.retry_after = response.headers.get("Retry-After")
                    raise error
                if response.status_code != 200:
                    raise ValueError("Unexpected provider response")
                if (
                    response.headers.get("Content-Encoding", "identity").lower()
                    != "identity"
                ):
                    raise ValueError("Unexpected content encoding")
                if exact:
                    media = (
                        response.headers.get("Content-Type", "")
                        .partition(";")[0]
                        .strip()
                        .lower()
                    )
                    if media in ("text/html", "application/xhtml+xml"):
                        raise PermissionError("Unexpected access page")
                if strict and (
                    "Content-Length" not in response.headers
                    or response.headers.get("Transfer-Encoding")
                ):
                    raise ValueError("Expected fixed HTTP framing")
                if "Content-Length" in response.headers:
                    length = int(response.headers["Content-Length"])
                    if not 0 <= length <= limit or (exact and length != limit):
                        raise ValueError("Transfer exceeds byte limit")
            except Exception:
                response.close()
                raise

        transport = _pooch().HTTPDownloader(
            timeout=45,
            chunk_size=65536,
            allow_redirects=redirects,
            progressbar=progress,
            headers={
                "Accept-Encoding": "identity",
                "User-Agent": "thegeodesy (+https://github.com/thegeodesy/thegeodesy)",
            },
            hooks={"response": check},
        )
        with Path(output).open("wb") as stream:
            transport(url, _LimitedOutput(stream, limit), registry)
            if (length is not None and stream.tell() != length) or (
                exact and stream.tell() != limit
            ):
                raise ValueError("Incomplete transfer")

    return transfer


def _retrieve(url, directory, digest, downloader):
    """Stage one transfer in a caller-owned, empty directory."""
    pooch = _pooch()
    pooch.retrieve(
        url=url,
        known_hash=None if digest is None else "sha256:" + digest,
        path=directory,
        fname="payload",
        downloader=downloader,
    )
    path = Path(directory) / "payload"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular download")
    return path


def fetch_snapshot(url, *, max_bytes, sha256=None):
    """Download a bounded snapshot into temporary storage for inspection.

    Use this for a changing provider series or a fresh availability check.
    For reusable, independently verified inputs use `DatasetFile.fetch`.

    Parameters
    ----------
    url : str
        Fixed public HTTPS endpoint without credentials, query or redirects.
    max_bytes : int
        Positive maximum size of the response in bytes.
    sha256 : str, optional
        Independently approved lower-case hexadecimal SHA-256 digest.
        Omitting it leaves the returned bytes unverified.

    Returns
    -------
    bytes
        Complete response. The temporary directory is removed before return.
        No existing dataset cache is consulted or updated.

    Raises
    ------
    ImportError
        If the optional fetch dependencies are missing.
    ValueError
        For an invalid input, incomplete, empty or oversized response,
        unexpected HTTP status or incorrect digest.
    OSError
        If transfer, access or temporary storage fails.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Expected a positive byte limit")
    _validate_url(url)
    if urlsplit(url).query:
        raise ValueError("Snapshot URLs must not contain query parameters")
    if sha256 is not None:
        _validate_digest(sha256)
    with TemporaryDirectory() as root:
        path = _retrieve(url, root, sha256, _bounded(max_bytes))
        if not 0 < path.stat().st_size <= max_bytes:
            raise ValueError("Unexpected transfer size")
        return path.read_bytes()
