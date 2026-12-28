"""Check the identity and internal consistency of scheduled evidence."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import file_digest
from importlib.metadata import distributions
from itertools import pairwise
from pathlib import Path

from ._resources import LEVELS, TOKEN, contract, fingerprint, inventory_id, missing


def read_json(text):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate evidence key")
        return result

    def reject(_):
        raise ValueError("Non-finite evidence")

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta():
        raise ValueError("Expected UTC evidence")
    return stamp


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


def check_report(
    report, project, mode, inventory, *, run=None, revision=None, previous=False
):
    """Validate run provenance and complete, resource-specific level evidence."""
    from .monitoring import FAILURES, sanitise

    start = timestamp(report["started"])
    end = timestamp(report["completed"])
    if (
        report["schema"] != 2
        or (not previous and report["history_gap"] is not None)
        or (
            report["history_gap"] is not None
            and not str(report["history_gap"]).isdigit()
        )
        or report["project"] != project
        or report["mode"] != mode
        or report["trigger"] != "schedule"
        or report["attempt"] != "1"
        or not start <= end <= datetime.now(UTC)
        or end - start > timedelta(hours=3)
        or (run is not None and report["run"] != str(run))
        or (revision is not None and report["revision"] != revision)
        or not isinstance(report["installed"], str)
        or not isinstance(report["foundation"], str)
        or not TOKEN.fullmatch(report["installed"])
        or not TOKEN.fullmatch(report["foundation"])
        or report["installed"] == "uninstalled"
        or set(report["resources"]) != set(inventory)
        or report["inventory"] != inventory_id(inventory)
    ):
        raise ValueError("Unexpected scheduled report")
    for key, item in inventory.items():
        row = report["resources"][key]
        when = timestamp(row["last_attempt"])
        clean = sanitise(row, item["required"][mode])
        levels = row["levels"]
        incidents = row["incident_levels"]
        history = row["history"]
        manual = item["access"] == "manual"
        if (
            row["identity"] != contract(item)
            or row["contract"] != 2
            or row["adapter"] != item["adapter"]
            or any(row[k] != item[k] for k in ("provider", "edition", "access"))
            or not start <= when <= end
            or set(levels) != set(LEVELS)
            or row["status"] != clean["status"]
            or row.get("metrics", {}) != clean["metrics"]
            or row["event"] not in (None, "opened", "recovered")
            or row.get("freshness", "untested") != clean["freshness"]
            or row["required"] != list(item["required"][mode])
            or row["missing"] != missing(item, mode, row)
            or (row["status"] == "manual") != manual
            or type(row["attempts"]) is not int
            or row["attempts"]
            not in ([0] if manual else range(1, item["attempts"][mode] + 1))
            or row["reserved_bytes"] > item["run_budget"][mode]
            or (
                manual
                and (
                    any(v != "untested" for v in levels.values())
                    or row["incidents"]
                    or row["last_success"]
                )
            )
            or row["reserved_bytes"] != row["attempts"] * item["budget_bytes"]
            or row["incidents"] != sorted(incidents)
            or any(
                k not in FAILURES or not v or not set(v) <= set(LEVELS) | {"freshness"}
                for k, v in incidents.items()
            )
            or not 1 <= len(history) <= 35
            or history[-1]
            != {
                "at": row["last_attempt"],
                "status": row["status"],
                "event": row["event"],
            }
            or any(
                h["event"] not in (None, "opened", "recovered")
                or h["status"]
                not in FAILURES | {"manual", "healthy", "degraded", "partial"}
                for h in history
            )
            or any(timestamp(h["at"]) > when for h in history)
            or any(
                timestamp(x["at"]) > timestamp(y["at"]) for x, y in pairwise(history)
            )
            or any(set(h) != {"status", "event", "at"} for h in history)
            or (
                row["status"] in FAILURES
                and (row["status"] != "unavailable" or row["consecutive"] >= 2)
                and row["status"] not in incidents
            )
            or type(row["consecutive"]) is not int
            or row["consecutive"] < 1
            or any(
                k not in LEVELS or timestamp(v) > when
                for k, v in row["last_success"].items()
            )
            or any(
                row["last_success"].get(k) != row["last_attempt"]
                for k, v in levels.items()
                if v == "passed"
            )
            or (row["status"] in ("healthy", "degraded") and row["missing"])
        ):
            raise ValueError("Invalid resource evidence")
        if (
            not previous
            and not manual
            and (
                row["status"] not in ("healthy", "degraded")
                or incidents
                or row["missing"]
            )
        ):
            raise ValueError("Unresolved monitoring failure")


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
