"""Check the identity and internal consistency of candidate evidence."""

import json
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import distributions
from pathlib import Path

from ._resources import TOKEN, contract, fingerprint


def read_json(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate evidence key")
        return result

    def reject(_):
        raise ValueError("Non-finite evidence")

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def binding(directory, project):
    files = list(Path(directory).iterdir())
    if len(files) != 2 or not all(
        f.is_file() and not f.is_symlink() and f.name.startswith(project + "-")
        for f in files
    ):
        raise ValueError("Expected exactly the tested distributions")
    result = {}
    for suffix in (".whl", ".tar.gz"):
        (path,) = [f for f in files if f.name.endswith(suffix)]
        with path.open("rb") as stream:
            result[path.name] = file_digest(stream, "sha256").hexdigest()
    # The release job installs the wheel, never an editable source tree.
    # Compare its package files to the actual imported installation.
    from importlib import import_module
    from importlib.metadata import version
    from zipfile import ZipFile

    (wheel,) = Path(directory).glob("*.whl")
    installed = version(project)
    if (
        wheel.name.split("-")[1] != installed
        or f"{project}-{installed}.tar.gz" not in result
    ):
        raise ValueError("Candidate versions differ")
    package = Path(import_module(project).__file__).resolve().parent
    with ZipFile(wheel) as archive:
        members = [
            n
            for n in archive.namelist()
            if n.startswith(project + "/") and not n.endswith("/")
        ]
        if project + "/__init__.py" not in members or len(set(members)) != len(members):
            raise ValueError("Invalid wheel inventory")
        for name in members:
            local = (package.parent / name).resolve()
            if (
                not local.is_relative_to(package)
                or archive.read(name) != local.read_bytes()
            ):
                raise ValueError("Installed candidate differs from wheel")
    return result


def environment():
    return {d.name: d.version for d in distributions()}


def manual_review(record, item, revision, receipt):
    """Check a protected maintainer attestation, never infer remote availability."""
    if not record or not revision or revision == "local":
        return False
    if record.get("identity") != contract(item) or record.get("revision") != revision:
        return False
    if (
        not TOKEN.fullmatch(record.get("reviewer", ""))
        or record.get("date") != datetime.now(UTC).date().isoformat()
    ):
        return False
    if record.get("rights") is not True or record.get("route") != "local":
        return False
    if not isinstance(receipt, str) or fingerprint(record) != receipt:
        return False
    if set(record) != {
        "identity",
        "revision",
        "reviewer",
        "date",
        "rights",
        "route",
        "levels",
        "edition",
        "reference",
    }:
        return False
    if (
        not all(TOKEN.fullmatch(record[k]) for k in ("reference", "edition"))
        or record["edition"] == "pending"
    ):
        return False
    if item["edition"] != "pending" and record["edition"] != item["edition"]:
        return False
    return record["levels"] == dict.fromkeys(item["required"]["candidate"], "passed")
