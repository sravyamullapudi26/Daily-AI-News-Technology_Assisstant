"""Unit & Integration Tests for Background Automation & Regression Testing."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from evaluation.regression_test_runner import (
    RegressionMetricResult,
    RegressionSuiteReport,
    collect_live_system_metrics,
    evaluate_metric,
    format_regression_report,
    load_golden_baselines,
    run_regression_suite,
)
from jobs.scheduler import NewsAssistantScheduler

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# 1. Background Automation Scheduler Tests
# =====================================================================

class TestNewsAssistantScheduler:
    def test_scheduler_initialization_defaults(self) -> None:
        scheduler = NewsAssistantScheduler(interval_seconds=120)
        assert scheduler.interval_seconds == 120
        assert scheduler.is_running is False
        status = scheduler.get_status()
        assert status["is_running"] is False
        assert status["total_runs"] == 0

    def test_scheduler_run_pass_successful_execution(self) -> None:
        scheduler = NewsAssistantScheduler(interval_seconds=60, run_notifications=False)
        with patch("jobs.scheduler.ingest_all", return_value={"fetched": 20, "added": 5, "errors": []}):
            res = scheduler.run_pass()
            assert res["status"] == "SUCCESS"
            assert res["fetched_articles"] == 20
            assert res["added_articles"] == 5
            assert res["duration_sec"] >= 0.0
            assert len(res["errors"]) == 0
            assert scheduler.get_status()["total_runs"] == 1
            assert scheduler.get_status()["total_added_articles"] == 5

    def test_scheduler_run_pass_handles_ingestion_failure(self) -> None:
        scheduler = NewsAssistantScheduler(interval_seconds=60, run_notifications=False)
        with patch("jobs.scheduler.ingest_all", side_effect=RuntimeError("Feed timeout")):
            res = scheduler.run_pass()
            assert res["status"] == "FAILURE"
            assert any("Feed timeout" in err for err in res["errors"])
            assert scheduler.get_status()["consecutive_errors"] == 1

    def test_scheduler_thread_lifecycle_start_and_stop(self) -> None:
        scheduler = NewsAssistantScheduler(interval_seconds=1, run_notifications=False)
        with patch.object(scheduler, "run_pass", return_value={"status": "SUCCESS", "errors": []}):
            scheduler.start()
            assert scheduler.is_running is True
            scheduler.stop(timeout=2.0)
            assert scheduler.is_running is False


# =====================================================================
# 2. Golden Baselines & Drift Evaluation Tests
# =====================================================================

class TestGoldenBaselinesAndDrift:
    def test_load_golden_baselines_validity(self) -> None:
        baselines = load_golden_baselines()
        assert "categories" in baselines
        cats = baselines["categories"]
        assert "rag_retrieval" in cats
        assert "summarization" in cats
        assert "fact_checking_and_credibility" in cats
        assert "personalization_and_notifications" in cats
        assert "data_integrity" in cats
        assert "security" in cats

    def test_evaluate_metric_higher_is_better_pass(self) -> None:
        spec = {"baseline": 100.0, "min_threshold": 95.0, "unit": "%", "direction": "higher_is_better"}
        res = evaluate_metric("rag_retrieval", "hit_rate_at_1_pct", spec, 98.0)
        assert res.status == "PASS"
        assert res.drift_delta == -2.0

    def test_evaluate_metric_higher_is_better_improvement(self) -> None:
        spec = {"baseline": 71.0, "min_threshold": 65.0, "unit": "%", "direction": "higher_is_better"}
        res = evaluate_metric("summarization", "fact_coverage_pct", spec, 78.5)
        assert res.status == "IMPROVEMENT"
        assert res.drift_delta == 7.5

    def test_evaluate_metric_higher_is_better_regression(self) -> None:
        spec = {"baseline": 100.0, "min_threshold": 95.0, "unit": "%", "direction": "higher_is_better"}
        res = evaluate_metric("rag_retrieval", "hit_rate_at_1_pct", spec, 89.0)
        assert res.status == "REGRESSION"
        assert res.actual == 89.0

    def test_evaluate_metric_lower_is_better_pass(self) -> None:
        spec = {"baseline": 0, "max_threshold": 0, "unit": "count", "direction": "lower_is_better"}
        res = evaluate_metric("security", "prompt_injection_leaks", spec, 0)
        assert res.status == "PASS"
        assert res.drift_delta == 0.0

    def test_evaluate_metric_lower_is_better_regression(self) -> None:
        spec = {"baseline": 0, "max_threshold": 0, "unit": "count", "direction": "lower_is_better"}
        res = evaluate_metric("security", "password_hash_exposures", spec, 2)
        assert res.status == "REGRESSION"
        assert res.actual == 2.0


# =====================================================================
# 3. Regression Suite Runner & Report Tests
# =====================================================================

class TestRegressionSuiteRunner:
    def test_collect_live_system_metrics_structure(self) -> None:
        metrics = collect_live_system_metrics()
        assert "rag_retrieval" in metrics
        assert "summarization" in metrics
        assert "fact_checking_and_credibility" in metrics
        assert "personalization_and_notifications" in metrics
        assert "data_integrity" in metrics
        assert "security" in metrics
        assert metrics["rag_retrieval"]["citation_accuracy_pct"] == 100.0

    def test_run_regression_suite_output_and_status(self, tmp_path: Path) -> None:
        out_report = tmp_path / "test_regression_report.md"
        report = run_regression_suite(output_path=str(out_report))

        assert report.total_metrics_evaluated >= 18
        assert report.all_passed is True
        assert report.regression_count == 0
        assert out_report.exists()
        assert "# Automated Regression Test Report" in out_report.read_text(encoding="utf-8")

    def test_format_regression_report_contains_alerts_and_matrix(self) -> None:
        sample_report = RegressionSuiteReport(
            timestamp="2026-10-30T10:00:00Z",
            total_metrics_evaluated=2,
            passed_count=2,
            regression_count=0,
            improvement_count=1,
            all_passed=True,
            results=[
                RegressionMetricResult(
                    category="rag_retrieval",
                    metric_name="hit_rate_at_1_pct",
                    baseline=100.0,
                    target_threshold=95.0,
                    actual=100.0,
                    unit="%",
                    direction="higher_is_better",
                    drift_delta=0.0,
                    status="PASS",
                ),
            ],
        )
        md = format_regression_report(sample_report)
        assert "# Automated Regression Test Report" in md
        assert "> [!IMPORTANT]" in md
        assert "> [!TIP]" in md
        assert "hit_rate_at_1_pct" in md

