"""Local verification and explicit retrieval with a synthetic transport."""

import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from thegeodesy.data import DatasetFile, DatasetManifest
from thegeodesy.data.records import load_record, save_record

CONTENT = b"a\r\nb\r\n"
FILE = DatasetFile(
    "series",
    "2025",
    "station/a.dat",
    len(CONTENT),
    sha256(CONTENT).hexdigest(),
    "https://example.org/series",
)


def test_offline_relocation_and_missing_downloader(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pooch", None)
    root = tmp_path / "inputs"
    manifest = DatasetManifest([FILE])
    with pytest.raises(FileNotFoundError, match="series"):
        manifest.verify(root)
    with pytest.raises(ImportError, match="fetch"):
        FILE.fetch(root)
    with pytest.raises(ValueError, match="locally"):
        replace(FILE, url=None).fetch(root)
    assert not root.exists()
    path = root / FILE.filename
    path.parent.mkdir(parents=True)
    path.write_bytes(CONTENT)
    save_record(root / "inputs.json", manifest)
    moved = root.rename(tmp_path / "moved")
    reopened = load_record(moved / "inputs.json")

    assert reopened == manifest
    target = moved / FILE.filename
    assert reopened.verify(moved) == {"series": target}
    assert FILE.fetch(moved) == target

    for corrupt in (b"a\nb\n", CONTENT[::-1]):
        target.write_bytes(corrupt)
        for check in (FILE.verify, FILE.fetch):
            with pytest.raises(ValueError, match="series"):
                check(moved)
        assert target.read_bytes() == corrupt


def test_explicit_fetch_checks_bytes_before_publication(tmp_path):
    pytest.importorskip("pooch")
    calls = []

    def download(url, output, pooch):
        calls.append(url)
        assert not (tmp_path / FILE.filename).exists()
        Path(output).write_bytes(CONTENT)

    with pytest.raises(ValueError, match="bytes"):
        replace(FILE, size=1).fetch(tmp_path, downloader=download)
    assert not (tmp_path / FILE.filename).exists()
    path = FILE.fetch(tmp_path, downloader=download)
    assert path.read_bytes() == CONTENT
    assert FILE.fetch(tmp_path, downloader=download) == path
    assert calls == [FILE.url, FILE.url]


@pytest.mark.parametrize("fault", ["corrupt", "interrupted", "missing", "concurrent"])
def test_failed_transfer_leaves_existing_files_untouched(tmp_path, fault):
    pytest.importorskip("pooch")
    path = tmp_path / FILE.filename

    def transfer(url, output, pooch):
        if fault == "missing":
            raise ConnectionError("offline")
        Path(output).write_bytes(CONTENT[::-1] if fault == "corrupt" else CONTENT)
        if fault == "interrupted":
            raise OSError("interrupted")
        if fault == "concurrent":
            path.write_bytes(b"other")

    with pytest.raises((ValueError, OSError), match="series"):
        FILE.fetch(tmp_path, downloader=transfer)
    if fault == "concurrent":
        assert path.read_bytes() == b"other"
        assert list(path.parent.iterdir()) == [path]
    else:
        assert not list(path.parent.iterdir())


@pytest.mark.parametrize(
    "name",
    ["../x", "a/../x", "a//x", "./x", "/x", "a/", "C:x", "a\\b", "con.txt", "AUX"],
)
def test_invalid_input_name(name):
    with pytest.raises(ValueError):
        replace(FILE, filename=name)


def test_symlink_and_manifest_conflicts(tmp_path):
    elsewhere = tmp_path / "external"
    elsewhere.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "station").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        FILE.fetch(root)
    assert not list(elsewhere.iterdir())
    for invalid in (
        FILE,
        replace(FILE, id="two", filename="station"),
        replace(FILE, id="two", filename="STATION/a.dat"),
    ):
        with pytest.raises(ValueError):
            DatasetManifest([FILE, invalid])
    for bad in (
        {"url": "https://name:password@example.org/x"},
        {"url": "file:///a"},
        {"size": True},
        {"sha256": "abc"},
    ):
        with pytest.raises(ValueError):
            replace(FILE, **bad)


def test_normalised_names_and_valid_concurrent_writer(tmp_path):
    with pytest.raises(ValueError, match="Conflicting"):
        DatasetManifest(
            [
                replace(FILE, filename="café/file"),
                replace(FILE, id="another", filename="cafe\u0301/file"),
            ]
        )

    pytest.importorskip("pooch")
    path = tmp_path / FILE.filename

    def transfer(url, output, pooch):
        Path(output).write_bytes(CONTENT)
        path.write_bytes(CONTENT)

    assert FILE.fetch(tmp_path, downloader=transfer) == path
    assert path.read_bytes() == CONTENT


def test_snapshots_never_use_or_populate_cache(tmp_path, monkeypatch):
    from unittest.mock import patch

    from thegeodesy.data import fetch_snapshot

    pooch = pytest.importorskip("pooch")
    monkeypatch.setattr(pooch, "os_cache", lambda *_: pytest.fail("Cache accessed"))
    paths = []

    def transfer(self, url, output, registry):
        paths.append(Path(output.stream.name))
        output.write(CONTENT)

    monkeypatch.setattr(pooch.HTTPDownloader, "__call__", transfer)
    with patch("pooch.retrieve", wraps=pooch.retrieve) as retrieve:
        for expected in (None, FILE.sha256):
            assert (
                fetch_snapshot(FILE.url, max_bytes=len(CONTENT), sha256=expected)
                == CONTENT
            )
            assert retrieve.call_args.kwargs["known_hash"] == (
                None if expected is None else "sha256:" + expected
            )
        with pytest.raises(ValueError, match="SHA256"):
            fetch_snapshot(FILE.url, max_bytes=len(CONTENT), sha256="0" * 64)
        with pytest.raises(ValueError, match="byte limit"):
            fetch_snapshot(FILE.url, max_bytes=1)
    assert len({path.parent for path in paths}) == 4
    assert not any(path.parent.exists() for path in paths)


def test_snapshots_validate_before_downloading(monkeypatch):
    from thegeodesy.data import fetch_snapshot

    monkeypatch.setitem(sys.modules, "pooch", None)
    for url in (
        "http://example.org",
        "https://user@example.org",
        "https://example.org/?key=123",
    ):
        with pytest.raises(ValueError):
            fetch_snapshot(url, max_bytes=3)
    for limit in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            fetch_snapshot(FILE.url, max_bytes=limit)
    with pytest.raises(ValueError):
        fetch_snapshot(FILE.url, max_bytes=5, sha256="bad")
    with pytest.raises(ImportError, match="fetch"):
        fetch_snapshot(FILE.url, max_bytes=5)


def test_snapshot_redirects_and_rate_limits(monkeypatch):
    from unittest.mock import Mock

    from thegeodesy.data import fetch_snapshot

    pytest.importorskip("pooch")
    requests = pytest.importorskip("requests")
    for code, exception in (
        (302, PermissionError),
        (403, PermissionError),
        (429, OSError),
        (503, OSError),
    ):
        response = requests.Response()
        response.status_code = code
        response.headers.update(
            {"Location": "https://example.org/elsewhere", "Retry-After": "30"}
        )
        response.close = Mock()
        send = Mock(return_value=response)
        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
        with pytest.raises(exception) as failure:
            fetch_snapshot(FILE.url, max_bytes=16)
        if code in (429, 503):
            assert failure.value.retry_after == "30"
        response.close.assert_called_once()
        assert send.call_count == 1
