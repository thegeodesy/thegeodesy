"""Aggregate public status on a separate host using read-only gh access.

Run with python -m thegeodesy.data.supervision DIRECTORY at 19:00 UTC.
Serve only DIRECTORY/status.json and DIRECTORY/index.html. Keep the
append-only notifications.jsonl outside the public route. Exit nonzero
while a watchdog or resource needs attention.
"""

import argparse
import html
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ._evidence import timestamp
from ._resources import LEVELS, TOKEN
from .heartbeat import verify_watchdog
from .monitoring import FAILURES

_PROJECTS = ("thegeodesy", "pygeoid", "gmeterpy")


def _collect(project, stamp):
    old = os.environ.get("GH_REPO")
    try:
        os.environ["GH_REPO"] = "thegeodesy/" + project
        result = verify_watchdog(project, stamp, inspect_failure=True)
    finally:
        if old is None:
            os.environ.pop("GH_REPO", None)
        else:
            os.environ["GH_REPO"] = old
    rows = {}
    details = {}
    for mode, check in result["checks"].items():
        if check["status"] not in ("healthy", "failed"):
            raise ValueError("Missing check")
        if check["status"] != "healthy":
            rows[mode + "/watchdog"] = "failed"
        if not check.get("resources"):
            raise ValueError("Missing resource coverage")
        for name, row in check["resources"].items():
            if not TOKEN.fullmatch(name) or row["status"] not in FAILURES | {
                "healthy",
                "manual",
                "degraded",
                "partial",
            }:
                raise ValueError("Unknown resource")
            identifier = mode + "/" + name
            rows[identifier] = row["status"]
            if (
                not TOKEN.fullmatch(check["installed"])
                or not TOKEN.fullmatch(check["foundation"])
                or set(row["levels"]) != set(LEVELS)
                or any(
                    v
                    not in (
                        "passed",
                        "failed",
                        "untested",
                        "manual",
                        "partial",
                        "unverified",
                        "skipped",
                    )
                    for v in row["levels"].values()
                )
                or row["access"] not in ("public", "manual")
                or row["freshness"] not in ("fresh", "stale", "untested", "unknown")
                or any(
                    not all(c.isalnum() or c in " ()-_.+,:" for c in row[k])
                    for k in ("edition", "provider")
                )
                or not set(row["last_success"]) <= set(LEVELS)
            ):
                raise ValueError("Unsafe summary")
            details[identifier] = dict(
                provider=row["provider"],
                edition=row["edition"],
                access=row["access"],
                installed=check["installed"],
                foundation=check["foundation"],
                levels=row["levels"],
                last_attempt=timestamp(row["last_attempt"]).isoformat(),
                freshness=row["freshness"],
                last_success={
                    k: timestamp(v).isoformat() for k, v in row["last_success"].items()
                },
            )

            for failure in row["incidents"]:
                if failure not in FAILURES:
                    raise ValueError("Invalid incident")
                rows[mode + "/" + name + "/" + failure] = failure
    return rows, details


def publish(directory, stamp):
    """Write safe status and durable incident transitions, returning open incidents."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / "status.json"
    prior = json.loads(status.read_text()) if status.exists() else {}
    previous = set(prior.get("open", []))
    current = set()
    summary = {}
    details = {}
    for project in _PROJECTS:
        try:
            rows, records = _collect(project, stamp)
            details.update({project + "/" + k: v for k, v in records.items()})
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
        ):
            rows = {"watchdog": "unknown"}
            current.update(key for key in previous if key.startswith(project + "/"))
        for key, state in rows.items():
            name = project + "/" + key
            summary[name] = state
            if state not in ("healthy", "degraded", "manual"):
                current.add(name)
    with (directory / "notifications.jsonl").open("a") as events:
        for event, keys in (
            ("opened", current - previous),
            ("recovered", previous - current),
        ):
            for key in sorted(keys):
                line = json.dumps(dict(at=stamp.isoformat(), incident=key, event=event))
                print(line, file=events)
                print(line, flush=True)
    expires = stamp + timedelta(hours=26)
    payload = dict(
        checked=stamp.isoformat(),
        expires=expires.isoformat(),
        resources=summary,
        details=details,
        open=sorted(current),
    )
    page = (
        '<meta charset="utf-8"><title>Source status</title><h1>Source monitoring</h1>'
    )
    page += f"<p>Checked {stamp.isoformat()}. Treat as unknown after {expires.isoformat()}.</p>"
    page += "<table><tr><th>Resource</th><th>State</th><th>Provider and edition</th><th>Levels</th><th>Freshness</th><th>Last attempt</th></tr>"
    for name, state in sorted(summary.items()):
        record = details.get(name, {})
        levels = " ".join(k + " " + v for k, v in record.get("levels", {}).items())
        cells = [
            name,
            state,
            record.get("provider", "") + " " + record.get("edition", ""),
            levels,
            record.get("freshness", "unknown"),
            record.get("last_attempt", "unknown"),
        ]
        page += (
            "<tr>" + "".join("<td>" + html.escape(v) + "</td>" for v in cells) + "</tr>"
        )
    for path, text in (
        (directory / "index.html", page + "</table>"),
        (status, json.dumps(payload, indent=2)),
    ):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(text)
        temporary.replace(path)
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    if publish(parser.parse_args().directory, datetime.now(UTC)):
        raise SystemExit("Review source incidents")
