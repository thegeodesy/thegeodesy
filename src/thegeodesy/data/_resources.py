"""Versioned policies for registered scientific resources."""

import hashlib
import json
import re
from importlib.metadata import version

from ._retrieval import _validate_digest, _validate_url

LEVELS = ("L1", "L2", "L3", "L4", "L5")
MODES = ("daily", "weekly", "monthly", "candidate")
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:+-]{0,100}")


def contract(item):
    # Approving a new rolling edition must not invalidate an older approved
    # transfer or alter the identity of the provider and its resource.
    return fingerprint({k: v for k, v in item.items() if k != "approved_sha256"})


def inventory_id(inventory):
    return fingerprint({k: contract(v) for k, v in inventory.items()})


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class Resource(dict):
    """Describe an adapter, its reviewed transfer limits and qualification policy.

    Levels are cumulative for ordinary files. The daily and weekly limits
    describe accessibility only. The full level applies to monthly and
    candidate checks. A schedule of (minor, level) pairs can tighten it.
    Budgets are in bytes per attempt. A full transfer is never retried.
    """

    def __init__(
        self,
        *,
        project,
        adapter,
        provider,
        edition,
        budget_bytes,
        capability,
        url=None,
        access="public",
        daily=1,
        weekly=2,
        full=2,
        gates=(),
        size_bytes=None,
        sha256=None,
        reason=None,
        **details,
    ):
        if not all(
            isinstance(x, str) and x.strip()
            for x in (project, adapter, provider, edition, capability)
        ):
            raise ValueError("Missing resource identity")
        if access not in ("public", "manual") or (access == "manual" and not reason):
            raise ValueError("Invalid access policy")
        if (
            type(budget_bytes) is not int
            or budget_bytes < 0
            or (access == "public" and not budget_bytes)
        ):
            raise ValueError("Invalid transfer budget")
        if access == "public":
            _validate_url(url)
        if size_bytes is not None and (
            type(size_bytes) is not int or not 0 < size_bytes <= budget_bytes
        ):
            raise ValueError("Invalid resource size")
        if (
            access == "public"
            and not sha256
            and full >= 3
            and capability not in {"rapid", "final"}
        ):
            raise ValueError("Missing pinned file digest")
        if sha256 is not None:
            _validate_digest(sha256)
            if full < 3:
                raise ValueError("Pinned downloads require full integrity")
        if access == "public" and full < 3 and not reason:
            raise ValueError("Discovery-only entries require a reason")
        approved = details.get("approved_sha256", ())
        for digest in approved:
            _validate_digest(digest)
        if not (1 <= daily <= weekly <= full <= 5) or any(
            type(x) is not int for x in (daily, weekly, full)
        ):
            raise ValueError("Invalid verification levels")
        match = re.match(r"^(\d+)\.(\d+)", version(project))
        if not match:
            raise ValueError("Unknown project version")
        major, minor = map(int, match.groups())
        for milestone, level in gates:
            if not 1 <= level <= 5 or milestone < 1:
                raise ValueError("Invalid milestone")
            if major or minor >= milestone:
                full = max(full, level)
        if (
            full >= 3
            and access == "public"
            and not sha256
            and "approved_sha256" not in details
        ):
            raise ValueError("Missing trusted digest policy")
        required = dict(
            daily=LEVELS[:daily],
            weekly=LEVELS[:weekly],
            monthly=LEVELS[:full],
            candidate=LEVELS[:full],
        )
        # Reserve the complete per-attempt allowance before a retry.
        # Rolling series and complete files are transferred at most once.
        attempts = {
            mode: 1
            if mode in ("monthly", "candidate") or capability in ("rapid", "final")
            else 3
            for mode in MODES
        }
        super().__init__(
            attempts=attempts,
            run_budget={mode: n * budget_bytes for mode, n in attempts.items()},
            contract=2,
            project=project,
            adapter=adapter,
            provider=provider,
            edition=edition,
            capability=capability,
            access=access,
            reason=reason,
            url=url,
            endpoint_sha256=hashlib.sha256(url.encode()).hexdigest() if url else None,
            budget_bytes=budget_bytes,
            size_bytes=size_bytes,
            sha256=sha256,
            required=required,
            gates=gates,
            **details,
        )


def missing(item, mode, row):
    """Return outstanding levels, including unsupported integrity assertions."""
    required = item["required"][mode]
    levels = row["levels"]
    metrics = row.get("metrics", {})
    gaps = {level for level in required if levels[level] != "passed"}
    if item["access"] == "public" and levels["L3"] == "passed":
        digest = metrics.get("sha256")
        size = metrics.get("bytes")
        if (
            not digest
            or (
                digest != item["sha256"]
                and digest not in item.get("approved_sha256", ())
            )
            or type(size) is not int
            or not 0 < size <= item["budget_bytes"]
            or (item.get("size_bytes") and size != item["size_bytes"])
        ):
            gaps.add("L3")
    if levels["L4"] == "passed" and not any(
        type(metrics.get(k)) is int and metrics[k] > 0
        for k in ("records", "stations", "constituents", "shoreline_members")
    ):
        gaps.add("L4")
    if levels["L5"] == "passed" and (
        not metrics.get("control") or levels["L4"] != "passed"
    ):
        gaps.add("L5")
    if levels["L5"] == "passed" and any(
        metrics.get(k) != v for k, v in item.get("controls", {}).items()
    ):
        gaps.add("L5")
    if levels["L5"] == "passed" and item.get("reference") is not None:
        actual = metrics.get("max_error_uGal")
        if (
            type(actual) not in (float, int)
            or not 0 <= actual <= item["reference"]["absolute_uGal"]
        ):
            gaps.add("L5")
    if item.get("maximum_lag_days"):
        names = (
            ("pole_lag_days", "ut1_lag_days")
            if "minimum_prediction_days" in item
            else ("final_lag_days",)
        )
        if (
            row.get("freshness") != "fresh"
            or any(
                type(metrics.get(k)) is not int
                or not 0 <= metrics[k] <= item["maximum_lag_days"]
                for k in names
            )
            or (
                "minimum_prediction_days" in item
                and (
                    type(metrics.get("prediction_days")) is not int
                    or metrics["prediction_days"] < item["minimum_prediction_days"]
                )
            )
        ):
            gaps.add("freshness")
    return sorted(gaps)
