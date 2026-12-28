"""Read scheduled GitHub Actions evidence without granting providers a token."""

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from ._evidence import check_report, read_json, timestamp

DAYS = {"daily": 2, "weekly": 8, "monthly": 35}


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True, timeout=60)


def latest(mode, runs, now):
    """Exclude manual dispatches and reruns from scheduler evidence."""
    for run in runs:
        if (
            run["display_title"] != f"Sources {mode}"
            or run["event"] != "schedule"
            or run["run_attempt"] != 1
        ):
            continue
        age = now - datetime.fromisoformat(run["created_at"])
        if age < timedelta() or age > timedelta(days=DAYS[mode]):
            raise ValueError("Overdue check")
        if run["status"] != "completed":
            if age > timedelta(hours=3):
                raise ValueError("Stuck check")
            continue
        if run["conclusion"] not in ("success", "failure"):
            raise ValueError("Incomplete check")
        return run["id"]
    raise ValueError("Missing check")


def due_date(mode, today):
    """Expected scheduled date at the afternoon watchdog check (UTC)."""
    if mode == "daily":
        return today
    if mode == "weekly":
        return today - timedelta(days=(today.weekday() - 1) % 7)
    if today.day < 8:
        today = today.replace(day=1) - timedelta(days=1)
    return today.replace(day=8)


def find_report(mode, *, project, inventory, watchdog=False, release=False):
    workflow = "data-integrity" if mode == "monthly" else "data-sources"
    url = "repos/{owner}/{repo}/actions/workflows/" + workflow + ".yml"
    if json.loads(gh("api", url))["state"] != "active":
        raise ValueError("Disabled monitor")
    runs = json.loads(gh("api", url + "/runs?event=schedule&branch=main&per_page=50"))
    current = datetime.now(UTC)
    scheduled = [
        row
        for row in runs["workflow_runs"]
        if str(row["id"]) != os.getenv("GITHUB_RUN_ID")
    ]
    matching = [row for row in scheduled if row["display_title"] == f"Sources {mode}"]
    if (
        not matching
        and not watchdog
        and not release
        and runs.get("total_count", 51) <= 50
    ):
        return {"bootstrap": True}
    if matching and matching[0]["run_attempt"] != 1:
        raise ValueError("Rerun cannot supply scheduled evidence")
    run = latest(mode, scheduled, current)
    entry = next(row for row in scheduled if row["id"] == run)
    if watchdog or release:
        # Allow scheduled probes to complete before the afternoon watchdog.
        today = current.date()
        cutoff = today if current.hour >= 12 else today - timedelta(days=1)
        if timestamp(entry["created_at"]).date() not in {
            due_date(mode, cutoff),
            due_date(mode, today),
        }:
            raise ValueError("Missed scheduled run")
    artifacts = json.loads(
        gh("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run}/artifacts")
    )
    if not any(
        a["name"] == "sources-" + mode and not a["expired"]
        for a in artifacts["artifacts"]
    ):
        raise ValueError("Missing report")
    with TemporaryDirectory() as folder:
        gh("run", "download", str(run), "--name", "sources-" + mode, "--dir", folder)
        path = Path(folder) / "report.json"
        if path.is_symlink() or path.stat().st_size > 4_000_000:
            raise ValueError("Invalid scheduled artifact")
        report = read_json(path.read_text())
    if (
        not timestamp(entry["created_at"])
        <= timestamp(report["started"])
        <= timestamp(report["completed"])
        <= timestamp(entry["updated_at"])
    ):
        raise ValueError("Report outside workflow run")
    check_report(
        report,
        project,
        mode,
        inventory,
        run=run,
        revision=entry["head_sha"],
        previous=not release,
    )
    if watchdog:
        report["scheduled_failure"] = (
            entry["conclusion"] != "success"
            or report["history_gap"] is not None
            or any(
                r["incidents"] or r["status"] not in ("healthy", "degraded", "manual")
                for r in report["resources"].values()
            )
        )
    if release and entry["conclusion"] != "success":
        raise ValueError("Scheduled checks failed")
    return report


def verify_watchdog(project, current, *, inspect_failure=False):
    """Require the latest completed scheduled watchdog and inspect its artefact."""
    url = "repos/{owner}/{repo}/actions/workflows/data-watchdog.yml"
    if json.loads(gh("api", url))["state"] != "active":
        raise ValueError("Disabled watchdog")
    runs = json.loads(gh("api", url + "/runs?event=schedule&branch=main&per_page=5"))[
        "workflow_runs"
    ]
    expected = (current - timedelta(hours=18)).date()
    if not runs:
        raise ValueError("Missing scheduled watchdog")
    entry = runs[0]
    if (
        entry["event"] != "schedule"
        or entry["run_attempt"] != 1
        or entry["conclusion"]
        not in (("success", "failure") if inspect_failure else ("success",))
        or not expected <= timestamp(entry["created_at"]).date() <= current.date()
    ):
        raise ValueError("Missing successful watchdog")
    with TemporaryDirectory() as folder:
        gh(
            "run",
            "download",
            str(entry["id"]),
            "--name",
            "source-status",
            "--dir",
            folder,
        )
        status = read_json((Path(folder) / "status.json").read_text())
    if (
        status["project"] != project
        or not timestamp(entry["created_at"])
        <= timestamp(status["checked"])
        <= timestamp(entry["updated_at"])
        <= current
        or set(status["checks"]) != set(DAYS)
        or (
            not inspect_failure
            and any(
                row["status"] != "healthy" or not row["resources"]
                for row in status["checks"].values()
            )
        )
    ):
        raise ValueError("Incomplete watchdog evidence")
    return status


def main():
    """Validate scheduled evidence before restoring history or reporting health."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--previous", choices=DAYS)
    group.add_argument("--release", action="store_true")
    args = parser.parse_args()
    manifest = read_json(Path("source-inventory.json").read_text())
    inventory = manifest["inventory"]
    project = manifest["project"]
    if args.release:
        verify_watchdog(project, datetime.now(UTC))
    summary = {}
    failed = False
    for mode in [args.previous] if args.previous else DAYS:
        try:
            report = find_report(
                mode,
                project=project,
                inventory=inventory,
                watchdog=not args.previous and not args.release,
                release=args.release,
            )
            if args.previous:
                Path("previous.json").write_text(json.dumps(report, allow_nan=False))
            else:
                failed |= report.get("scheduled_failure", False)
                summary[mode] = dict(
                    run=report["run"],
                    completed=report["completed"],
                    installed=report["installed"],
                    foundation=report["foundation"],
                    status="failed" if report.get("scheduled_failure") else "healthy",
                    resources={
                        k: {
                            name: row.get(name, "untested")
                            for name in (
                                "provider",
                                "edition",
                                "freshness",
                                "status",
                                "levels",
                                "last_success",
                                "incidents",
                                "last_attempt",
                                "identity",
                                "access",
                            )
                        }
                        for k, row in report["resources"].items()
                    },
                )
        except (
            subprocess.SubprocessError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ):
            if args.previous:
                Path("previous.json").write_text('{"history_unavailable":true}')
                print(
                    "::warning::History unavailable, continuing observations with an explicit gap"
                )
                continue
            failed = True
            summary[mode] = {"status": "unknown"}
            print(mode, "scheduled evidence unavailable")
    if not args.previous:
        Path("status.json").write_text(
            json.dumps(
                dict(
                    project=project,
                    checked=datetime.now(UTC).isoformat(),
                    checks=summary,
                ),
                allow_nan=False,
            )
        )
    if failed:
        raise SystemExit("Check scheduled source monitors")
