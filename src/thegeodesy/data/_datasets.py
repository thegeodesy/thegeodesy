"""Offline integrity checks and explicit acquisition of identified inputs."""

import os
import re
from collections.abc import Mapping, Set
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize

from ._retrieval import (
    _bounded,
    _pooch,
    _retrieve,
    _text,
    _validate_digest,
    _validate_url,
)


class TransferError(OSError):
    """A download or its digest verification failed during staging."""


def _relative(name):
    if not _text(name):
        raise ValueError("Expected a relative input name")
    for part in name.split("/"):
        if (
            not part
            or part in (".", "..")
            or part.endswith((".", " "))
            or any(c in part for c in '\\:*?"<>|')
            or re.fullmatch(
                r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
                part.split(".")[0].rstrip().upper(),
            )
        ):
            raise ValueError("Expected a portable relative input name")
    return name.split("/")


@dataclass(frozen=True, slots=True)
class DatasetFile:
    """Identify a specific edition by its original bytes.

    Parameters
    ----------
    id, edition : str
        Stable input identifier and provider edition.
    filename : str
        Relative path beneath the selected root, with forward slashes.
    size : int
        Expected byte count before extraction or newline conversion.
    sha256 : str
        Lower-case SHA-256 digest of the original file, in hexadecimal.
    url : str, optional
        Public HTTPS source without credentials. Omit for local inputs.
        A URL alone never initiates a transfer.

    Notes
    -----
    Use an independently verified digest from a trusted manifest.
    Byte identity alone does not determine scientific suitability or
    permission to redistribute a dataset.

    Examples
    --------
    >>> from hashlib import sha256
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from thegeodesy.data import DatasetFile
    >>> data = b"abc"
    >>> entry = DatasetFile("sample", "1", "a.dat", 3, sha256(data).hexdigest())
    >>> with TemporaryDirectory() as root:
    ...     _ = (Path(root) / "a.dat").write_bytes(data)
    ...     entry.verify(root).name
    'a.dat'
    """

    id: str
    edition: str
    filename: str
    size: int
    sha256: str
    url: str | None = None

    def __post_init__(self):
        if not _text(self.id) or not _text(self.edition):
            raise ValueError("Expected an input ID and edition")
        _relative(self.filename)
        if type(self.size) is not int or self.size < 0:
            raise ValueError("Expected a nonnegative byte count")
        _validate_digest(self.sha256)
        if self.url is not None:
            _validate_url(self.url)

    def _path(self, root):
        path = Path(root).resolve()
        for part in _relative(self.filename):
            path = path / part
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"{self.id}: symbolic link in input path")
        return path

    def _check(self, path):
        if not path.exists():
            raise FileNotFoundError(f"{self.id}: missing {self.filename}")
        if not path.is_file() or path.stat().st_size != self.size:
            raise ValueError(f"{self.id}: expected a regular file of {self.size} bytes")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{self.id}: SHA-256 mismatch for {self.filename}")
        return path

    def verify(self, root):
        """Return the verified absolute Path under a local input root.

        Read the file without writing, fetching or importing a downloader.
        Raise FileNotFoundError for missing inputs and ValueError for
        unsafe paths, incorrect sizes or mismatched digests.
        """
        return self._check(self._path(root))

    def verify_path(self, path):
        """Check an explicitly supplied local file independently of its name.

        Resolve links to existing files, then return the verified absolute
        target path. Missing files raise FileNotFoundError. A size or SHA-256
        mismatch raises ValueError. Use verify(root) for managed cache paths,
        where symbolic links are prohibited.
        """
        return self._check(Path(path).resolve(strict=True))

    def fetch(self, root, *, downloader=None, progress=False):
        """Fetch a missing input explicitly and return its verified local Path.

        Parameters
        ----------
        root : path-like
            Cache directory. A valid existing file is reused offline.
            A mismatched existing file is never replaced.
        downloader : callable, optional
            Pooch transport accepting URL, output path and Pooch instance.
            By default use the shared HTTPS downloader.
        progress : bool, optional
            Show transfer progress with the default downloader. Requires
            tqdm. A custom downloader controls its own progress display.

        Returns
        -------
        pathlib.Path
            Original bytes verified by size and SHA-256. A successful
            transfer creates the file without replacing concurrent writes.

        Raises
        ------
        ImportError
            If a download is required and the fetch extra is absent.
        TransferError
            Download or staged digest verification failed. Interrupted
            transfers are discarded. The original cause is retained.
        ValueError, OSError
            Local-only entries, file mismatches and filesystem errors.
        """
        path = self._path(root)
        if path.exists():
            return self._check(path)
        if self.url is None:
            raise ValueError(f"{self.id}: supply {self.filename} locally")
        _pooch()
        if downloader is None:
            downloader = _bounded(
                self.size, exact=True, redirects=True, progress=progress
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            # Fail before transferring large archives on incompatible volumes.
            probe = Path(staging) / "probe"
            probe.touch()
            try:
                os.link(probe, Path(staging) / "link")
            except OSError as exc:
                raise OSError("Select a writable cache supporting hard links") from exc
            try:
                payload = _retrieve(self.url, staging, self.sha256, downloader)
            except Exception as exc:
                raise TransferError(
                    f"{self.id}: transfer or verification failed"
                ) from exc
            self._check(payload)
            try:
                os.link(payload, self._path(root))
            except FileExistsError:
                return self.verify(root)
        return path


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Ordered, portable inventory of distinct DatasetFile inputs.

    The manifest contains relative names only. Save it using
    `thegeodesy.data.records.save_record` and verify against any local root.
    Duplicate IDs and conflicting file or directory names raise ValueError.
    """

    entries: tuple[DatasetFile, ...]

    def __post_init__(self):
        if isinstance(self.entries, Mapping | Set):
            raise TypeError("Expected ordered dataset entries")
        entries = tuple(self.entries)
        if not entries or not all(isinstance(e, DatasetFile) for e in entries):
            raise ValueError("Expected one or more DatasetFile entries")
        if len({e.id for e in entries}) != len(entries):
            raise ValueError("Duplicate dataset ID")
        names = {normalize("NFC", e.filename.casefold()) for e in entries}
        if len(names) != len(entries) or any(
            "/".join(parts[:i]) in names
            for name in names
            for parts in [name.split("/")]
            for i in range(1, len(parts))
        ):
            raise ValueError("Conflicting input names")
        object.__setattr__(self, "entries", entries)

    def verify(self, root):
        """Verify all local entries in order and return paths keyed by ID.

        The first missing or mismatched entry raises an error as in
        `DatasetFile.verify`. No partial mapping is returned.
        """
        return {e.id: e.verify(root) for e in self.entries}
