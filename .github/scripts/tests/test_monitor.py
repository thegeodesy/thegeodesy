"""Exercise scheduling, escalation, redaction and recovery without a network."""

import json
import sys
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from thegeodesy.data import heartbeat
from thegeodesy.data import monitoring as monitor


def resource(**updates):
    return monitor.Resource(
        **(
            dict(
                project="thegeodesy",
                provider="archive",
                edition="2026",
                adapter="fixture-1",
                url="https://example.org",
                budget_bytes=32,
                capability="test",
                reason="Fixture route",
            )
            | updates
        )
    )


SOURCE = resource()
GOOD = {"levels": {"L1": "passed", "L2": "passed"}}


class MonitorTests(unittest.TestCase):
    def test_manual_and_unknown_access(self):
        manual = resource(access="manual", reason="Agreement required")
        monitor.validate({"atlas": manual})
        probe = Mock()
        row = monitor.observe("atlas", manual, "daily", probe, {})
        self.assertEqual(row["status"], "manual")
        probe.assert_not_called()
        with self.assertRaises(ValueError):
            monitor.validate({"https://unknown": SOURCE})
        with self.assertRaises(ValueError):
            monitor.validate({"atlas": dict(SOURCE, access="manual")})

    def test_incident_history(self):
        probe = Mock(return_value=GOOD)

        def observe(previous):
            return monitor.observe("atlas", SOURCE, "daily", probe, previous)

        first = observe({})
        self.assertEqual(set(first["last_success"]), {"L1", "L2"})
        probe.side_effect = HTTPError(
            "url", 429, "secret", {"Retry-After": "600"}, None
        )
        one = observe(first)
        self.assertEqual(one["attempts"], 1)
        self.assertIsNone(one["event"])
        two = observe(one)
        self.assertEqual(two["event"], "opened")
        three = observe(two)
        self.assertIsNone(three["event"])
        self.assertEqual(first["last_success"], three["last_success"])
        self.assertNotIn("secret", json.dumps(three))
        probe.side_effect = None
        self.assertEqual(observe(three)["event"], "recovered")
        changed = monitor.observe(
            "atlas", dict(SOURCE, edition="2027"), "daily", probe, three
        )
        self.assertEqual(len(changed["history"]), 1)

    def test_retry_and_failure_classes(self):
        with patch.object(monitor.time, "sleep") as sleep:
            probe = Mock(
                side_effect=[
                    HTTPError("url", 503, "", {"Retry-After": "7"}, None),
                    GOOD,
                ]
            )
            self.assertEqual(
                monitor.inspect_source("a", "daily", probe)["status"], "degraded"
            )
            sleep.assert_called_once_with(7)
        for error, status in [
            (PermissionError, "access"),
            (ValueError, "content"),
            (RuntimeError, "format"),
            (KeyError, "unknown"),
        ]:
            probe = Mock(side_effect=error("sensitive"))
            row = monitor.observe("atlas", SOURCE, "weekly", probe, {})
            self.assertEqual(row["status"], status)
            self.assertEqual(row["event"], "opened")
            self.assertNotIn("sensitive", json.dumps(row))
            self.assertEqual(probe.call_count, 1)

    def test_incomplete_levels(self):
        result = monitor.sanitise(
            dict(GOOD, freshness="stale", metrics={"url": "https://x"})
        )
        self.assertEqual(result["status"], "stale")
        self.assertFalse(result["metrics"])
        self.assertEqual(result["levels"]["L3"], "untested")
        for evidence, status in [("unverified", "partial"), ("failed", "failed")]:
            row = monitor.sanitise({"levels": {"L1": "passed", "L3": evidence}})
            self.assertEqual(row["status"], status)

    def test_scheduled_heartbeat(self):
        now = datetime.now(UTC)
        run = dict(
            id=1,
            display_title="Sources daily",
            event="schedule",
            run_attempt=1,
            status="completed",
            conclusion="failure",
            created_at=now.isoformat(),
        )
        self.assertEqual(heartbeat.latest("daily", [run], now), 1)
        for changes in [
            dict(event="workflow_dispatch"),
            dict(run_attempt=2),
            dict(conclusion="cancelled"),
            dict(display_title="Sources weekly"),
            dict(created_at=(now - timedelta(days=3)).isoformat()),
            dict(
                status="in_progress", created_at=(now - timedelta(hours=4)).isoformat()
            ),
        ]:
            with self.assertRaises(ValueError):
                heartbeat.latest("daily", [dict(run, **changes)], now)
        responses = [{"state": "active"}, {"workflow_runs": [run]}, {"artifacts": []}]
        with (
            patch.object(
                heartbeat, "gh", side_effect=map(json.dumps, responses)
            ) as api,
            self.assertRaises(ValueError),
        ):
            heartbeat.find_report(
                "daily", project="thegeodesy", inventory={"station": SOURCE}
            )

        self.assertEqual(
            api.call_args.args[1], "repos/{owner}/{repo}/actions/runs/1/artifacts"
        )

    def test_partial_coverage_only_resolves_observed_failures(self):
        item = resource(full=3, sha256="a" * 64)
        probe = Mock(side_effect=PermissionError)
        initial = monitor.observe("eop", item, "monthly", probe, {})
        probe.side_effect = ValueError
        changed = monitor.observe("eop", item, "monthly", probe, initial)
        probe.side_effect = None
        probe.return_value = GOOD
        partial = monitor.observe("eop", item, "monthly", probe, changed)
        self.assertEqual(partial["status"], "unknown")
        self.assertIn("content", partial["incidents"])
        self.assertNotIn("access", partial["incidents"])
        probe.return_value = dict(
            levels=dict(L1="passed", L2="passed", L3="passed"),
            metrics=dict(bytes=32, sha256="a" * 64),
        )
        restored = monitor.observe("eop", item, "monthly", probe, partial)
        self.assertEqual(restored["incidents"], [])

    def test_missed_schedule(self):
        stamp = date(2027, 1, 1)
        self.assertEqual(heartbeat.due_date("daily", stamp), stamp)
        self.assertEqual(heartbeat.due_date("weekly", stamp), date(2026, 12, 29))
        self.assertEqual(heartbeat.due_date("monthly", stamp), date(2026, 12, 8))

    def test_report_survives_resource_failure(self):
        providers = SimpleNamespace(
            PROJECT="thegeodesy",
            inventory=lambda: {"first": SOURCE, "second": SOURCE},
            probe=Mock(side_effect=[ValueError("private"), GOOD]),
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            with (
                patch.object(sys, "argv", ["monitor", "daily", "--output", str(path)]),
                patch.dict(
                    monitor.os.environ,
                    GITHUB_EVENT_NAME="local",
                    GITHUB_STEP_SUMMARY=str(path.with_suffix(".md")),
                ),
                patch("builtins.print"),
                self.assertRaises(SystemExit),
            ):
                monitor.run(providers, folder)
            self.assertNotIn("private", path.read_text())
            report = json.loads(path.read_text())
            self.assertEqual(report["foundation"], monitor.version("thegeodesy"))
            rows = report["resources"]
            self.assertEqual(rows["first"]["status"], "content")
            self.assertEqual(rows["second"]["status"], "healthy")


def test_installed_entry_points(monkeypatch):
    """Both scripts delegate to the installed foundation in this checkout."""
    import runpy
    import sys
    from unittest.mock import Mock

    from thegeodesy.data import heartbeat, monitoring

    scripts = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(scripts))
    runner = Mock()
    watchdog = Mock()
    monkeypatch.setattr(monitoring, "run", runner)
    monkeypatch.setattr(heartbeat, "main", watchdog)

    runpy.run_path(str(scripts / "monitor.py"), run_name="__main__")
    runner.assert_called_once_with(
        sys.modules["providers"], scripts.parent / "workflows"
    )
    runpy.run_path(str(scripts / "heartbeat.py"), run_name="__main__")
    watchdog.assert_called_once_with()


def test_scheduled_history_is_scoped_to_its_project(tmp_path, monkeypatch):
    providers = SimpleNamespace(
        PROJECT="thegeodesy",
        inventory=lambda: {"station": SOURCE},
        probe=Mock(return_value=GOOD),
    )
    report = tmp_path / "report.json"
    prior = tmp_path / "prior.json"
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setattr(
        sys,
        "argv",
        ["monitor", "daily", "--output", str(report), "--previous", str(prior)],
    )
    monkeypatch.setenv("GITHUB_RUN_ID", "100")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    prior.write_text('{"bootstrap":true}')
    monitor.run(providers, tmp_path)
    first = json.loads(report.read_text())
    monkeypatch.setenv("GITHUB_RUN_ID", "101")
    for change, expected in [
        ({}, 2),
        ({"project": "another"}, 1),
        ({"mode": "weekly"}, 1),
        ({"schema": 1}, 1),
        ({"trigger": "manual"}, 1),
    ]:
        prior.write_text(json.dumps(first | change))
        if change:
            import pytest

            with pytest.raises(ValueError):
                monitor.run(providers, tmp_path)
            continue
        monitor.run(providers, tmp_path)
        row = json.loads(report.read_text())["resources"]["station"]
        assert len(row["history"]) == expected


def test_incomplete_candidate_cannot_resolve_an_integrity_incident():
    item = resource(full=3, sha256="a" * 64)
    first = monitor.observe(
        "a",
        item,
        "candidate",
        lambda *_: dict(levels={"L3": "failed"}, status="content"),
        {},
    )
    for response in (
        dict(levels={"L1": "passed"}),
        dict(levels={}, status="degraded"),
        dict(levels={"L1": "passed", "L3": "skipped"}),
        dict(
            levels=dict(L1="passed", L2="passed", L3="passed"),
            metrics={"bytes": 32, "sha256": "b" * 64},
        ),
    ):
        row = monitor.observe(
            "a", item, "candidate", Mock(return_value=response), first
        )
        assert "content" in row["incidents"]
        assert "L3" in row["missing"]
        assert row["status"] not in ("healthy", "degraded")
        assert "L3" not in row["last_success"]


def test_report_provenance_and_optional_levels(tmp_path, monkeypatch):
    from copy import deepcopy

    import pytest

    item = resource()
    providers = SimpleNamespace(
        PROJECT="thegeodesy",
        inventory=lambda: {"one": item},
        probe=lambda *_: dict(levels=dict(L1="passed", L2="unverified")),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_RUN_ID", "12")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    Path("start").write_text('{"bootstrap":true}')
    monkeypatch.setattr(sys, "argv", ["monitor", "daily", "--previous", "start"])
    monitor.run(providers, tmp_path)
    report = json.loads(Path("report.json").read_text())

    def check(value):
        monitor.check_report(
            value,
            "thegeodesy",
            "daily",
            providers.inventory(),
            run=12,
            revision="a" * 40,
        )

    check(report)
    for change in (
        dict(run="21"),
        dict(revision="b" * 40),
        dict(resources={}),
        dict(completed="2000-01-01T00:00:00Z"),
        dict(history_gap="9"),
    ):
        with pytest.raises(ValueError):
            check(report | change)
    for change in (
        dict(attempts=0),
        dict(reserved_bytes=0),
        dict(identity="c" * 64),
        dict(last_success={}),
        dict(required=[]),
        dict(status="manual"),
    ):
        altered = deepcopy(report)
        altered["resources"]["one"].update(change)
        with pytest.raises(ValueError):
            check(altered)
    Path("start").write_text('{"history_unavailable":true}')
    with pytest.raises(SystemExit):
        monitor.run(providers, tmp_path)
    gap = json.loads(Path("report.json").read_text())
    assert gap["history_gap"] == "12" and gap["resources"]["one"]["attempts"] == 1


def test_watchdog_checks_actual_artifact():
    now = datetime.now(UTC)
    run = dict(
        id=14,
        display_title="Sources daily",
        event="schedule",
        run_attempt=1,
        status="completed",
        conclusion="success",
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
        head_sha="a" * 40,
    )
    calls = iter(
        [
            {"state": "active"},
            {"workflow_runs": [run]},
            {"artifacts": [{"name": "sources-daily", "expired": False}]},
        ]
    )

    def gh(*args):
        if args[0] == "run":
            (Path(args[-1]) / "report.json").write_text('{"resources":{}}')
            return ""
        return json.dumps(next(calls))

    import pytest

    with (
        patch.object(heartbeat, "gh", side_effect=gh) as api,
        pytest.raises((KeyError, ValueError)),
    ):
        heartbeat.find_report(
            "daily", project="thegeodesy", inventory={"a": SOURCE}, watchdog=True
        )
    assert api.call_args.args[:2] == ("run", "download")


def test_approval_and_contract_binding():
    from thegeodesy.data._evidence import manual_review
    from thegeodesy.data._resources import contract, fingerprint

    assert contract(resource(approved_sha256=())) == contract(
        resource(approved_sha256=("1" * 64,))
    )
    assert contract(resource(url="https://example.org/change")) != contract(SOURCE)
    item = resource(access="manual", edition="pending")
    record = dict(
        identity=contract(item),
        revision="a" * 40,
        reviewer="observer",
        date=datetime.now(UTC).date().isoformat(),
        rights=True,
        route="local",
        edition="v2",
        reference="review-3",
        levels={"L1": "passed", "L2": "passed"},
    )
    assert manual_review(record, item, "a" * 40, fingerprint(record))
    assert not manual_review(record, item, "a" * 40, "0" * 64)
    assert not manual_review(
        record | {"rights": False}, item, "a" * 40, fingerprint(record)
    )
    assert not manual_review(record, item, "b" * 40, fingerprint(record))


def test_supervision_is_persistent_and_detects_missing_status(tmp_path, monkeypatch):
    from thegeodesy.data import supervision

    now = datetime.now(UTC)
    monkeypatch.setattr(supervision, "_collect", Mock(side_effect=ValueError))
    assert len(supervision.publish(tmp_path, now)) == 3
    supervision.publish(tmp_path, now)
    log = tmp_path / "notifications.jsonl"
    assert len(log.read_text().splitlines()) == 3
    monkeypatch.setattr(
        supervision, "_collect", lambda *_: ({"daily/site": "healthy"}, {})
    )
    assert not supervision.publish(tmp_path, now)
    assert log.read_text().count("recovered") == 3


def test_release_requires_qualified_distributions():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    release = (workflows / "release.yml").read_text()
    assert "needs: [checks, qualify]" in release
    assert "needs: [publish, qualify]" in release
    assert "heartbeat.py --release" in release
    assert "monitor.py candidate --distributions dist" in release
    assert release.count("needs.qualify.outputs.manifest") == 2
    assert "environment: source-review" in release
    for job in ("data-watchdog", "data-sources", "data-integrity"):
        workflow = (workflows / (job + ".yml")).read_text()
        assert workflow.index("inventory --manifest") < workflow.index("heartbeat.py")
