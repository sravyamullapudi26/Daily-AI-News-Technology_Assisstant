"""Automated unit and integration tests for LLM cost and resource tracking."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from evaluation.track_llm_resources import (
    compute_cloud_cost,
    extract_ollama_metadata,
    format_resource_report,
    LLMRunMetrics,
    SystemResourceMonitor,
    evaluate_llm_query,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ===========================================================================
# 1. Ollama Telemetry & Extraction Tests
# ===========================================================================

class TestOllamaTelemetryExtraction:
    def test_extract_from_dictionary(self):
        sample_dict = {
            "prompt_eval_count": 150,
            "prompt_eval_duration": 500_000_000,
            "eval_count": 85,
            "eval_duration": 2_000_000_000,
            "total_duration": 2_500_000_000,
        }
        meta = extract_ollama_metadata(sample_dict)
        assert meta["prompt_eval_count"] == 150
        assert meta["eval_count"] == 85
        assert meta["eval_duration"] == 2_000_000_000

    def test_extract_from_object_or_pydantic_model(self):
        @dataclass
        class MockPydanticModel:
            prompt_eval_count: int
            prompt_eval_duration: int
            eval_count: int
            eval_duration: int
            total_duration: int

            def model_dump(self):
                return {
                    "prompt_eval_count": self.prompt_eval_count,
                    "prompt_eval_duration": self.prompt_eval_duration,
                    "eval_count": self.eval_count,
                    "eval_duration": self.eval_duration,
                    "total_duration": self.total_duration,
                }

        obj = MockPydanticModel(
            prompt_eval_count=200,
            prompt_eval_duration=800_000_000,
            eval_count=120,
            eval_duration=3_000_000_000,
            total_duration=3_800_000_000,
        )
        meta = extract_ollama_metadata(obj)
        assert meta["prompt_eval_count"] == 200
        assert meta["eval_count"] == 120
        assert meta["eval_duration"] == 3_000_000_000


# ===========================================================================
# 2. Cloud Cost Calculation Formula Tests
# ===========================================================================

class TestCloudCostFormulas:
    def test_gpt4o_mini_pricing_calculation(self):
        # 1,000,000 prompt tokens ($0.15) + 1,000,000 output tokens ($0.60) = $0.75
        cost = compute_cloud_cost(1_000_000, 1_000_000, "gpt-4o-mini")
        assert abs(cost - 0.75) < 0.0001

        # 500 prompt tokens + 100 completion tokens
        cost_small = compute_cloud_cost(500, 100, "gpt-4o-mini")
        expected = (500 / 1e6 * 0.15) + (100 / 1e6 * 0.60)
        assert abs(cost_small - round(expected, 6)) < 1e-7

    def test_claude_haiku_pricing_calculation(self):
        # 1,000,000 input ($0.80) + 1,000,000 output ($4.00) = $4.80
        cost = compute_cloud_cost(1_000_000, 1_000_000, "claude-3-5-haiku")
        assert abs(cost - 4.80) < 0.0001

    def test_gemini_flash_pricing_calculation(self):
        # 1,000,000 input ($0.075) + 1,000,000 output ($0.30) = $0.375
        cost = compute_cloud_cost(1_000_000, 1_000_000, "gemini-1-5-flash")
        assert abs(cost - 0.375) < 0.0001

    def test_unknown_model_returns_zero(self):
        assert compute_cloud_cost(1000, 1000, "nonexistent-model") == 0.0


# ===========================================================================
# 3. Hardware Resource Monitoring via psutil
# ===========================================================================

class TestHardwareMonitoring:
    def test_system_resource_monitor_samples_memory_and_cpu(self):
        monitor = SystemResourceMonitor(interval_sec=0.01)
        monitor.start()

        # Simulate brief CPU & memory workload
        _ = [i**2 for i in range(100_000)]

        avg_cpu, peak_mem = monitor.stop()
        assert peak_mem > 0.0, "Peak memory should be positive (MB)"
        assert avg_cpu >= 0.0, "Average CPU percentage should be non-negative"

    def test_evaluate_llm_query_offline_fallback(self):
        articles = [
            {
                "id": "art-01",
                "title": "LLM Hardware Evaluation Article",
                "summary": "Benchmarking CPU and memory under quantized model execution.",
                "category": "AI Research",
                "published_at": "2026-10-25T12:00:00Z",
            }
        ]

        # Force Ollama offline to test graceful measurement and fallback metrics
        with patch("ollama.chat", side_effect=ConnectionRefusedError("Offline")):
            metrics = evaluate_llm_query(
                query="What does the article say about benchmarking CPU?",
                articles=articles,
                model="llama3.2:1b",
                run_id="test-run",
            )

            assert isinstance(metrics, LLMRunMetrics)
            assert metrics.used_ollama is False
            assert metrics.prompt_tokens > 0
            assert metrics.completion_tokens > 0
            assert metrics.peak_process_memory_mb > 0
            assert metrics.cloud_cost_gpt4o_mini_usd >= 0.0


# ===========================================================================
# 4. Report Formatting & Persistence Tests
# ===========================================================================

class TestReportGeneration:
    def test_format_resource_report_contains_key_sections(self):
        mock_metric = LLMRunMetrics(
            run_id="eval-01",
            query="Test query",
            model="llama3.2:1b",
            success=True,
            used_ollama=True,
            total_duration_sec=2.5,
            prompt_tokens=400,
            completion_tokens=150,
            total_tokens=550,
            prompt_tokens_per_sec=200.0,
            eval_tokens_per_sec=15.0,
            process_memory_start_mb=120.0,
            process_memory_end_mb=125.0,
            process_memory_delta_mb=5.0,
            peak_process_memory_mb=130.0,
            system_memory_used_gb=8.5,
            system_memory_percent=55.0,
            avg_cpu_percent=12.5,
            estimated_local_cost_usd=0.000005,
            cloud_cost_gpt4o_mini_usd=0.00015,
            cloud_cost_claude_haiku_usd=0.00092,
            cloud_cost_gemini_flash_usd=0.000075,
            answer_preview="Sample test answer preview text...",
        )
        report = format_resource_report([mock_metric])

        assert "# LLM Cost and Hardware Resource Evaluation Report" in report
        assert "Cloud Cost Comparison & ROI Analysis" in report
        assert "GPT-4o-mini" in report
        assert "Claude 3.5 Haiku" in report
        assert "Gemini 1.5 Flash" in report
        assert "Peak Process Memory" in report

    def test_markdown_report_file_generation(self, tmp_path: Path):
        mock_metric = LLMRunMetrics(
            run_id="eval-01",
            query="Test query",
            model="llama3.2:1b",
            success=True,
            used_ollama=True,
            total_duration_sec=2.5,
            prompt_tokens=400,
            completion_tokens=150,
            total_tokens=550,
            prompt_tokens_per_sec=200.0,
            eval_tokens_per_sec=15.0,
            process_memory_start_mb=120.0,
            process_memory_end_mb=125.0,
            process_memory_delta_mb=5.0,
            peak_process_memory_mb=130.0,
            system_memory_used_gb=8.5,
            system_memory_percent=55.0,
            avg_cpu_percent=12.5,
            estimated_local_cost_usd=0.000005,
            cloud_cost_gpt4o_mini_usd=0.00015,
            cloud_cost_claude_haiku_usd=0.00092,
            cloud_cost_gemini_flash_usd=0.000075,
            answer_preview="Sample test answer preview text...",
        )
        report_path = tmp_path / "test_llm_cost_resource_report.md"
        content = format_resource_report([mock_metric])
        report_path.write_text(content, encoding="utf-8")
        assert report_path.exists(), "Markdown report must be generated and written"
        assert "LLM Cost and Hardware Resource Evaluation Report" in content
        assert "Cloud Cost Comparison & ROI Analysis" in content

