"""Unit and functional tests for the performance benchmarking suite."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from evaluation.benchmark_performance import (
    BenchmarkResult,
    calculate_percentile,
    load_canonical_data,
    run_benchmark_task,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestBenchmarkingCalculations:
    def test_calculate_percentile_empty_data(self):
        assert calculate_percentile([], 50) == 0.0
        assert calculate_percentile([], 99) == 0.0

    def test_calculate_percentile_known_distributions(self):
        # 1 to 100
        data = list(range(1, 101))
        p50 = calculate_percentile(data, 50)
        p90 = calculate_percentile(data, 90)
        p99 = calculate_percentile(data, 99)
        assert abs(p50 - 50.5) < 0.1
        assert abs(p90 - 90.1) < 0.1
        assert abs(p99 - 99.01) < 0.1

    def test_run_benchmark_task_captures_metrics(self):
        counter = {"count": 0}

        def sample_task():
            counter["count"] += 1

        result = run_benchmark_task(
            name="Sample Task",
            task_fn=sample_task,
            total_requests=20,
            workers=4,
            warmup=2,
            target_p95_ms=50.0,
        )

        assert isinstance(result, BenchmarkResult)
        assert result.total_requests == 20
        assert result.successful_requests == 20
        assert result.failed_requests == 0
        assert result.throughput_rps > 0
        assert result.latency_p95_ms > 0
        assert result.status in ("EXCELLENT", "PASS")

    def test_run_benchmark_task_handles_failures(self):
        def failing_task():
            raise RuntimeError("Simulated failure")

        result = run_benchmark_task(
            name="Failing Task",
            task_fn=failing_task,
            total_requests=10,
            workers=2,
            warmup=0,
        )

        assert result.successful_requests == 0
        assert result.failed_requests == 10
        assert result.status == "DEGRADED"


class TestSubsystemWorkloads:
    def test_canonical_data_loading(self):
        articles, profiles, questions = load_canonical_data()
        assert len(articles) >= 90
        assert len(profiles) >= 20
        assert len(questions) >= 50

    def test_benchmark_report_file_generation(self, tmp_path: Path):
        from evaluation.benchmark_performance import format_markdown_report, run_benchmark_task
        res = run_benchmark_task(
            name="RAG Lexical Retrieval",
            task_fn=lambda: None,
            total_requests=10,
            workers=2,
        )
        content = format_markdown_report([res], [2])
        report_path = tmp_path / "test_performance_report.md"
        report_path.write_text(content, encoding="utf-8")
        assert report_path.exists()
        assert "Performance & Load Testing Benchmark Report" in content
        assert "RAG Lexical Retrieval" in content
        assert "Throughput" in content

