"""Exercise source checks and release qualification without a network."""

import json
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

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
        row = monitor.observe("atlas", manual, "daily", probe)
        self.assertEqual(row["status"], "manual")
        probe.assert_not_called()
        with self.assertRaises(ValueError):
            monitor.validate({"https://unknown": SOURCE})
        with self.assertRaises(ValueError):
            monitor.validate({"atlas": dict(SOURCE, access="manual")})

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
            row = monitor.observe("atlas", SOURCE, "weekly", probe)
            self.assertEqual(row["status"], status)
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
    """The monitor delegates to the installed foundation in this checkout."""
    import runpy
    import sys
    from unittest.mock import Mock

    from thegeodesy.data import monitoring

    scripts = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(scripts))
    runner = Mock()
    monkeypatch.setattr(monitoring, "run", runner)

    runpy.run_path(str(scripts / "monitor.py"), run_name="__main__")
    runner.assert_called_once_with(
        sys.modules["providers"], scripts.parent / "workflows"
    )


def test_candidate_requires_complete_current_evidence(tmp_path, monkeypatch):
    import pytest

    monkeypatch.chdir(tmp_path)
    item = resource(full=3, sha256="a" * 64)
    good = dict(
        levels=dict(L1="passed", L2="passed", L3="passed"),
        metrics=dict(bytes=32, sha256="a" * 64),
    )
    providers = SimpleNamespace(
        PROJECT="thegeodesy", inventory=lambda: {"a": item}, probe=Mock()
    )
    monkeypatch.setattr(sys, "argv", ["monitor", "candidate"])
    for response in (
        GOOD,
        good | {"status": "degraded"},
        good | {"freshness": "stale"},
        good | {"metrics": dict(bytes=32, sha256="b" * 64)},
        dict(levels=dict(L1="passed", L2="passed", L3="skipped")),
    ):
        providers.probe.return_value = response
        with pytest.raises(SystemExit):
            monitor.run(providers, tmp_path)
    providers.probe.return_value = good
    monitor.run(providers, tmp_path)
    assert json.loads(Path("report.json").read_text())["scope"] == "diagnostic"
    monkeypatch.setattr(
        sys, "argv", ["monitor", "candidate", "--entry", "a", "--distributions", "dist"]
    )
    with pytest.raises(ValueError, match="coverage"):
        monitor.run(providers, tmp_path)


def test_schedule_is_independent_and_cannot_qualify(tmp_path, monkeypatch):
    import pytest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    providers = SimpleNamespace(
        PROJECT="thegeodesy",
        inventory=lambda: {"a": SOURCE},
        probe=Mock(return_value=GOOD),
    )
    monkeypatch.setattr(sys, "argv", ["monitor", "daily"])
    monitor.run(providers, tmp_path)
    report = json.loads(Path("report.json").read_text())
    assert report["resources"]["a"]["status"] == "healthy"
    assert "artifacts" not in report and "scope" not in report
    for mode in ("daily", "inventory", "monthly"):
        monkeypatch.setattr(sys, "argv", ["monitor", mode, "--distributions", "dist"])
        with pytest.raises(ValueError, match="candidate"):
            monitor.run(providers, tmp_path)


def test_bound_candidate_requires_public_checks_and_manual_review(
    tmp_path, monkeypatch
):
    import pytest

    from thegeodesy.data._resources import contract, fingerprint

    manual = resource(access="manual", reason="Agreement required")
    providers = SimpleNamespace(
        PROJECT="thegeodesy",
        inventory=lambda: {"a": SOURCE, "b": manual},
        probe=Mock(return_value=GOOD),
    )
    record = dict(
        identity=contract(manual),
        revision="a" * 40,
        reviewer="observer",
        date=datetime.now(UTC).date().isoformat(),
        rights=True,
        route="local",
        edition=manual["edition"],
        reference="review-1",
        levels=GOOD["levels"],
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", record["revision"])
    monkeypatch.setenv("SOURCE_REVIEWS", json.dumps({"b": record}))
    monkeypatch.delenv("SOURCE_RECEIPTS", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["monitor", "candidate", "--distributions", "dist"]
    )
    binding = Mock(return_value={"fixture.whl": "b" * 64, "fixture.tar.gz": "c" * 64})
    monkeypatch.setattr(monitor, "binding", binding)
    with pytest.raises(SystemExit):
        monitor.run(providers, tmp_path)
    binding.assert_called_once_with(Path("dist"), providers.PROJECT)
    monkeypatch.setenv("SOURCE_RECEIPTS", json.dumps({"b": fingerprint(record)}))
    providers.probe.return_value = GOOD | {"status": "degraded"}
    with pytest.raises(SystemExit):
        monitor.run(providers, tmp_path)
    providers.probe.return_value = GOOD
    monitor.run(providers, tmp_path)
    report = json.loads(Path("report.json").read_text())
    assert report["scope"] == "release" and report["artifacts"] == binding.return_value
    assert report["resources"]["b"]["review"]["evidence_sha256"] == fingerprint(record)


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


def test_release_verifies_distributions_independently_of_sources():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    release = (workflows / "release.yml").read_text()
    assert "needs: [checks, verify]" in release
    assert "needs: [publish, verify]" in release
    assert release.count("needs.verify.outputs.manifest") == 2
    assert 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"' in release
    assert 'binding("dist", "thegeodesy")' in release
    assert "sha256sum -c candidate.sha256" in release
    assert release.count("if: github.event_name == 'release'") == 2
    for source in (
        "monitor.py",
        "qualify.py",
        "source-review",
        "source-qualification",
        "SOURCE_",
        "data-integrity.yml",
        "data-sources.yml",
    ):
        assert source not in release
    assert "continue-on-error" not in release


def test_source_diagnostics_run_separately():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    assert not (workflows / "data-watchdog.yml").exists()
    assert (
        "Report overdue source checks" in (workflows / "data-sources.yml").read_text()
    )
    for job in ("data-sources", "data-integrity"):
        workflow = (workflows / (job + ".yml")).read_text()
        assert "schedule:" in workflow and "--previous" not in workflow
        assert 'monitor.py "$MODE"' in workflow
