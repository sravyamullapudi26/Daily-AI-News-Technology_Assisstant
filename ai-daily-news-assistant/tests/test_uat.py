"""Automated Unit & Acceptance Tests for User Acceptance Testing (UAT) Engine."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from evaluation.run_uat import (
    UATExecutiveReport,
    UATScenarioResult,
    execute_persona_advocate,
    execute_persona_engineer,
    execute_persona_executive,
    execute_persona_researcher,
    format_uat_markdown_report,
    run_all_uat_scenarios,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestUATScenarios:
    def test_researcher_persona_scenarios_pass(self) -> None:
        results = execute_persona_researcher()
        assert len(results) == 2
        for r in results:
            assert r.persona_name == "Dr. Elena Rostova"
            assert r.status == "PASS"
            assert len(r.verified_elements) > 0

    def test_executive_persona_scenarios_pass(self) -> None:
        results = execute_persona_executive()
        assert len(results) == 2
        for r in results:
            assert r.persona_name == "Marcus Vance"
            assert r.status == "PASS"
            assert len(r.verified_elements) > 0

    def test_engineer_persona_scenarios_pass(self) -> None:
        results = execute_persona_engineer()
        assert len(results) == 2
        for r in results:
            assert r.persona_name == "Priya Sharma"
            assert r.status == "PASS"
            assert len(r.verified_elements) > 0

    def test_advocate_persona_scenarios_pass(self) -> None:
        results = execute_persona_advocate()
        assert len(results) == 2
        for r in results:
            assert r.persona_name == "Alex Chen"
            assert r.status == "PASS"
            assert len(r.verified_elements) > 0

    def test_run_all_uat_scenarios_generates_report(self, tmp_path: Path) -> None:
        out_file = tmp_path / "test_uat_report.md"
        report = run_all_uat_scenarios(output_path=str(out_file))

        assert report.total_scenarios == 8
        assert report.passed_scenarios == 8
        assert report.failed_scenarios == 0
        assert report.overall_pass_rate_pct == 100.0
        assert report.business_signoff_status == "ACCEPTED"
        assert out_file.exists()
        assert "# User Acceptance Testing (UAT) Executive Report" in out_file.read_text(encoding="utf-8")

    def test_format_uat_markdown_report_structure(self) -> None:
        sample_report = UATExecutiveReport(
            timestamp="2026-10-30T10:00:00Z",
            total_scenarios=2,
            passed_scenarios=2,
            failed_scenarios=0,
            overall_pass_rate_pct=100.0,
            user_personas_evaluated=1,
            business_signoff_status="ACCEPTED",
            results=[
                UATScenarioResult(
                    scenario_id="UAT-01",
                    persona_name="Tester",
                    persona_role="QA Lead",
                    title="Sample Acceptance Scenario",
                    acceptance_criteria="System performs action",
                    status="PASS",
                    execution_time_sec=0.1,
                    observations="All verified",
                    verified_elements=["Element A", "Element B"],
                )
            ],
        )
        md = format_uat_markdown_report(sample_report)
        assert "# User Acceptance Testing (UAT) Executive Report" in md
        assert "> [!IMPORTANT]" in md
        assert "> [!TIP]" in md
        assert "ACCEPTED FOR RELEASE" in md

