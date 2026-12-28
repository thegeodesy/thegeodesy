"""Run one registered source check at a time and emit sanitised evidence."""

import argparse
import json
import math
import os
import random
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import HTTPError

from ._evidence import binding, check_report, environment, manual_review, read_json
from ._resources import LEVELS, MODES, TOKEN, Resource, contract, inventory_id, missing

FAILURES = {"unavailable", "access", "content", "format", "stale", "unknown", "failed"}


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def validate(inventory):
    if not inventory:
        raise ValueError("No registered providers")
    for key, item in inventory.items():
        if not TOKEN.fullmatch(key) or key == "all":
            raise ValueError("Invalid resource key")
        if not isinstance(item, Resource):
            raise ValueError("Expected a versioned resource")
        if not item["provider"] or not item["edition"]:
            raise ValueError("Missing resource identity")
        if item["access"] not in {"public", "manual"}:
            raise ValueError("Unsupported access class")
        if item["access"] == "manual" and not item.get("reason"):
            raise ValueError("Manual access needs a reason")


def delay(error, attempt):
    """Do not retry before a provider deadline or sleep past the retry budget."""
    seconds = getattr(error, "retry_after", None)
    if isinstance(error, HTTPError):
        seconds = error.headers.get("Retry-After") if error.headers else None
    if seconds is None:
        return 2**attempt + random.random()
    try:
        seconds = float(seconds)
    except ValueError:
        try:
            seconds = (
                parsedate_to_datetime(seconds) - datetime.now(UTC)
            ).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, seconds) if math.isfinite(seconds) and seconds <= 30 else None


def sanitise(result, required=LEVELS):
    levels = dict.fromkeys(LEVELS, "untested")
    for key, value in result["levels"].items():
        if key not in levels or value not in {
            "passed",
            "failed",
            "unverified",
            "untested",
            "partial",
            "manual",
            "skipped",
        }:
            raise RuntimeError("Invalid verification level")
        levels[key] = value
    status = result.get("status", "healthy")
    if status not in FAILURES | {"healthy", "partial", "manual", "degraded"}:
        raise RuntimeError("Unknown outcome")
    if "failed" in levels.values() and status not in FAILURES:
        status = "failed"
    if status in {"healthy", "degraded"} and (
        levels["L1"] != "passed"
        or any(levels[k] in ("unverified", "partial") for k in required)
    ):
        status = "partial"
    metrics = {}
    for key, value in result.get("metrics", {}).items():
        if TOKEN.fullmatch(key) and (
            (isinstance(value, (int, float)) and math.isfinite(value))
            or (isinstance(value, str) and TOKEN.fullmatch(value))
        ):
            metrics[key] = value
    freshness = result.get("freshness", "untested")
    if not isinstance(freshness, str) or not TOKEN.fullmatch(freshness):
        freshness = "unknown"
    if freshness == "stale":
        status = "stale"
    return dict(status=status, levels=levels, metrics=metrics, freshness=freshness)


def inspect_source(key, mode, probe, *, required=LEVELS, limit=None):
    """Retry transient failures only. Never record exception bodies or URLs."""
    http_status = None
    limit = limit or (1 if mode in ("monthly", "candidate") else 3)
    for attempt in range(1, limit + 1):
        try:
            result = sanitise(probe(key, mode), required)
            if attempt > 1 and result["status"] == "healthy":
                result["status"] = "degraded"
            return dict(result, attempts=attempt)
        except PermissionError:
            status = "access"
        except OSError as error:
            if isinstance(error, HTTPError):
                http_status = error.code
                error.close()
            if isinstance(error, HTTPError) and error.code in (401, 403, 407, 451):
                status = "access"
            elif (
                isinstance(error, HTTPError)
                and error.code < 500
                and error.code not in (408, 429)
            ):
                status = "content"
            else:
                status = "unavailable"
                wait = delay(error, attempt)
                if attempt < limit and wait is not None:
                    time.sleep(wait)
                    continue
        except ValueError:
            status = "content"
        except RuntimeError:
            status = "format"
        except Exception:
            status = "unknown"
        break
    return dict(
        status=status,
        attempts=attempt,
        http_status=http_status,
        levels=dict.fromkeys(LEVELS, "untested"),
    )


def transfer_exit(fetch):
    """Run an isolated fetch and encode its failure without disclosing error text."""
    import errno

    try:
        fetch()
    except PermissionError:
        return 21
    except ValueError:
        return 20
    except OSError as error:
        if error.errno == errno.EFBIG:
            return 20
        if error.errno in (errno.ENOSPC, errno.EROFS):
            return 23
        return 22
    except Exception:
        return 23
    return 0


def check_transfer(code):
    """Translate a child acquisition status into a monitoring exception."""
    if code == 0:
        return
    if code == 20:
        raise ValueError("Invalid archive")
    if code == 21:
        raise PermissionError("Provider access changed")
    if code == 22:
        raise OSError("Transfer failed")
    raise ChildFailure("Isolated check failed")


class ChildFailure(Exception):
    """The isolated process could not qualify the requested archive."""


def observe(key, item, mode, probe, previous):
    """Record one observation and resolve incidents only with matching evidence."""
    start = time.monotonic()
    stamp = now()
    identity = contract(item)
    if previous.get("identity") != identity:
        previous = {}
    if item["access"] == "manual":
        result = dict(
            status="manual", attempts=0, levels=dict.fromkeys(LEVELS, "untested")
        )
    else:
        result = inspect_source(
            key,
            mode,
            probe,
            required=item["required"][mode],
            limit=item["attempts"][mode],
        )
    gaps = missing(item, mode, result)
    levels = result["levels"]
    for k, category in (("L3", "content"), ("L4", "format"), ("L5", "failed")):
        if k in gaps and levels[k] == "passed":
            levels[k] = "failed"
            result["status"] = category
    if item["access"] == "public" and result["status"] not in FAILURES:
        if gaps or result["status"] == "manual":
            result["status"] = "unknown"
    status = result["status"]
    success = previous.get("last_success", {}).copy()
    for level, outcome in levels.items():
        if outcome == "passed" and level not in gaps:
            success[level] = stamp
    count = (
        previous.get("consecutive", 0) + 1 if previous.get("status") == status else 1
    )
    incidents = previous.get("incident_levels", {}).copy()
    opened = []
    recovered = []
    for failure, required in list(incidents.items()):
        if status == failure:
            continue
        if all(
            (
                result.get("freshness") == "fresh"
                if k == "freshness"
                else levels[k] == "passed"
            )
            and k not in gaps
            for k in required
        ):
            recovered.append(failure)
            del incidents[failure]
    if status in FAILURES and count >= (2 if status == "unavailable" else 1):
        affected = [k for k, v in levels.items() if v == "failed"]
        if not affected:
            affected = {
                "access": ["L2"],
                "unavailable": ["L1"],
                "stale": ["freshness"],
                "format": ["L4"] if "L4" in item["required"][mode] else ["L2"],
                "content": ["L3"] if "L3" in item["required"][mode] else ["L2"],
            }.get(status, gaps or list(item["required"][mode]))
        if status not in incidents:
            opened.append(status)
        incidents[status] = sorted(set(incidents.get(status, [])) | set(affected))
    event = "opened" if opened else "recovered" if recovered else None
    history = previous.get("history", [])[-34:]
    history.append(dict(at=stamp, status=status, event=event))
    attempts = result["attempts"]
    return dict(
        result,
        identity=identity,
        contract=item["contract"],
        adapter=item["adapter"],
        required=list(item["required"][mode]),
        missing=gaps,
        reserved_bytes=attempts * item["budget_bytes"],
        incidents=sorted(incidents),
        incident_levels=incidents,
        opened=opened,
        recovered=recovered,
        provider=item["provider"],
        edition=item["edition"],
        access=item["access"],
        reason=item["reason"],
        last_attempt=stamp,
        last_success=success,
        seconds=round(time.monotonic() - start, 3),
        consecutive=count,
        event=event,
        history=history,
    )


def run(providers, workflows):
    """Run the monitoring CLI for one project's registered resources.

    Parameters
    ----------
    providers : module
        Supplies PROJECT, inventory() and probe(key, mode). Only public
        entries are probed. Inventory validation runs without network I/O.
    workflows : path-like
        Directory containing the two dispatch workflows.

    Notes
    -----
    Parses command-line arguments. Writes sanitised JSON before raising
    SystemExit for failed observations or unresolved incidents.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "inventory"))
    inventory = providers.inventory()
    validate(inventory)
    parser.add_argument("--entry", choices=["all", *inventory], default="all")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--distributions", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    if args.mode == "inventory":
        for name in ("data-sources", "data-integrity"):
            path = Path(workflows) / (name + ".yml")
            options = re.findall(r'^ +- "([^"]+)"$', path.read_text(), re.MULTILINE)
            if sorted(options) != sorted(inventory):
                raise ValueError("Dispatch choices disagree with source inventory")
        if args.manifest:
            args.manifest.write_text(
                json.dumps(
                    dict(project=providers.PROJECT, inventory=inventory),
                    allow_nan=False,
                )
            )
        print(*inventory, sep="\n")
        return
    previous = {}
    gap = None
    if os.getenv("GITHUB_EVENT_NAME") == "schedule":
        if args.entry != "all" or not args.previous:
            raise ValueError("Scheduled checks require complete history")
        prior = read_json(args.previous.read_text())
        if prior == {"history_unavailable": True}:
            gap = os.environ["GITHUB_RUN_ID"]
        elif prior != {"bootstrap": True}:
            check_report(prior, providers.PROJECT, args.mode, inventory, previous=True)
            if prior["run"] == os.getenv("GITHUB_RUN_ID"):
                raise ValueError("Cannot replay this run")
            previous = prior["resources"]
            gap = prior["history_gap"]
            if gap and os.getenv("SOURCE_HISTORY_ACK") == args.mode + "-" + gap:
                gap = None
    try:
        installed = version(providers.PROJECT)
    except PackageNotFoundError:
        installed = "uninstalled"
    report = dict(
        project=providers.PROJECT,
        installed=installed,
        foundation=version("thegeodesy"),
        schema=2,
        history_gap=gap,
        inventory=inventory_id(inventory),
        attempt=os.getenv("GITHUB_RUN_ATTEMPT", "1"),
        mode=args.mode,
        started=now(),
        trigger=os.getenv("GITHUB_EVENT_NAME", "local"),
        revision=os.getenv("GITHUB_SHA", "local"),
        run=os.getenv("GITHUB_RUN_ID", "local"),
        resources={},
    )
    reviews = {}
    receipts = {}
    if args.mode == "candidate":
        report["dependencies"] = environment()
        report["scope"] = "diagnostic"
        if args.distributions:
            if args.entry != "all" or installed == "uninstalled":
                raise ValueError("Candidate requires full installed coverage")
            report["artifacts"] = binding(args.distributions, providers.PROJECT)
            report["scope"] = "release"
            receipts = read_json(os.getenv("SOURCE_RECEIPTS") or "{}")
            reviews = read_json(os.getenv("SOURCE_REVIEWS") or "{}")
    failed = bool(gap)
    if gap:
        print("::error::Missing scheduled history. Review gap", args.mode, gap)
    for key, item in inventory.items():
        if args.entry not in ("all", key):
            continue
        row = observe(key, item, args.mode, providers.probe, previous.get(key, {}))
        report["resources"][key] = row
        print(key, row["status"], row["event"] or "-", row["levels"], flush=True)
        if row["event"] and os.getenv("GITHUB_ACTIONS") == "true":
            severity = "warning" if row["event"] == "opened" else "notice"
            print(f"::{severity}::{key} {row['event']} ({row['status']})")
        if item["access"] == "manual":
            if args.mode == "candidate":
                record = reviews.get(key)
                if manual_review(record, item, report["revision"], receipts.get(key)):
                    row["review"] = dict(record, evidence_sha256=receipts[key])
                else:
                    failed = True
        elif (
            row["status"] not in ("healthy", "degraded")
            or row["incidents"]
            or row["missing"]
        ):
            failed = True
    report["completed"] = now()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as output:
            print("## Source monitoring", file=output)
            print(
                "Installed", providers.PROJECT, installed, "·", args.mode, file=output
            )
            print(
                "| Resource | Status | L1 | L2 | L3 | L4 | L5 | Freshness | Event |",
                file=output,
            )
            print(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |", file=output
            )
            for key, row in report["resources"].items():
                cells = [
                    key,
                    row["status"],
                    *row["levels"].values(),
                    row.get("freshness", "untested"),
                    row["event"] or "—",
                ]
                print("| " + " | ".join(cells) + " |", file=output)
    if failed:
        raise SystemExit("Review source monitoring evidence")
