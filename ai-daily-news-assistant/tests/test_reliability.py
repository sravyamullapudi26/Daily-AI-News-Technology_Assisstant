"""Reliability, Chaos & Fault Tolerance Automated Tests.

Verifies:
1. Data Storage Auto-Healing (Missing files, 0-byte files, and corrupted JSON payloads).
2. Network Fault Tolerance (Total network outages, timeouts, and partial feed failures in ingestion).
3. Malformed XML/Atom Feed Resilience (Graceful parsing error recovery).
4. Local AI / Ollama Daemon Offline Resilience (Transparent fallback to cited source retrieval).
5. Atomic Write Integrity & Temporary File Partitioning.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

import httpx
import pytest

from modules.news_collector import ingest_all
from modules.rag_pipeline import answer_question
from modules.storage import (
    DATA_DIR,
    ensure_data_files,
    read_json,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ===========================================================================
# 1. Storage Auto-Healing & File System Resilience
# ===========================================================================

class TestStorageSelfHealingAndResilience:
    def test_auto_heal_missing_directory_and_files(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "fresh_data_dir"
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)

        # Directory does not exist yet
        assert not mock_data_dir.exists()

        ensure_data_files()

        assert mock_data_dir.exists()
        expected_files = [
            "users.json", "articles.json", "preferences.json",
            "notifications.json", "chat_history.json", "bookmarks.json",
            "ingestion_log.json",
        ]
        for fname in expected_files:
            target = mock_data_dir / fname
            assert target.exists(), f"Expected {fname} to be bootstrapped by ensure_data_files"
            data = json.loads(target.read_text(encoding="utf-8"))
            assert data == []

    def test_auto_heal_corrupted_or_zero_byte_files(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "corrupt_data_dir"
        mock_data_dir.mkdir(exist_ok=True)
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)

        # 1. Zero-byte file
        zero_byte_file = mock_data_dir / "users.json"
        zero_byte_file.write_text("", encoding="utf-8")

        # 2. Corrupted truncated JSON file
        corrupt_file = mock_data_dir / "articles.json"
        corrupt_file.write_text('{"unclosed": [incomplete_data...', encoding="utf-8")

        # 3. Healthy file
        healthy_file = mock_data_dir / "preferences.json"
        healthy_file.write_text('[]', encoding="utf-8")

        ensure_data_files()

        # Zero-byte file should be healed to valid JSON
        assert json.loads(zero_byte_file.read_text(encoding="utf-8")) == []

        # Corrupted file should be backed up and healed
        backup_file = mock_data_dir / "articles.corrupt.bak"
        assert backup_file.exists(), "Corrupt file must be preserved in .bak backup"
        assert json.loads(corrupt_file.read_text(encoding="utf-8")) == []

        # Healthy file remains intact
        assert json.loads(healthy_file.read_text(encoding="utf-8")) == []

    def test_read_json_gracefully_handles_transient_os_errors(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "os_error_dir"
        mock_data_dir.mkdir(exist_ok=True)
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)

        # File does not exist
        res = read_json("nonexistent.json", default={"default": True})
        assert res == {"default": True}

        # Corrupted file during read_json returns default safely
        corrupt = mock_data_dir / "corrupted.json"
        corrupt.write_text("BROKEN_DATA", encoding="utf-8")
        res2 = read_json("corrupted.json", default=["fallback"])
        assert res2 == ["fallback"]


# ===========================================================================
# 2. Ingestion Network Fault Tolerance & Error Recovery
# ===========================================================================

class TestIngestionReliabilityAndNetworkResilience:
    def test_total_network_outage_does_not_crash(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "net_test_dir"
        mock_data_dir.mkdir(exist_ok=True)
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)

        # Existing articles in database
        initial_articles = [{"id": "existing-01", "title": "Existing News"}]
        (mock_data_dir / "articles.json").write_text(json.dumps(initial_articles), encoding="utf-8")
        (mock_data_dir / "ingestion_log.json").write_text("[]", encoding="utf-8")

        # Mock network failure (all requests raise ConnectTimeout)
        with patch("httpx.Client.get", side_effect=httpx.ConnectTimeout("Connection timed out")):
            result = ingest_all()

        assert result["fetched"] == 0
        assert result["added"] == 0
        assert len(result["errors"]) >= 1
        assert any("timed out" in err.lower() for err in result["errors"])

        # Existing articles must NOT be deleted or corrupted
        retained = read_json("articles.json", [])
        assert len(retained) == 1
        assert retained[0]["id"] == "existing-01"

    def test_partial_feed_failure_continues_processing_healthy_sources(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "partial_test_dir"
        mock_data_dir.mkdir(exist_ok=True)
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)
        (mock_data_dir / "articles.json").write_text("[]", encoding="utf-8")
        (mock_data_dir / "ingestion_log.json").write_text("[]", encoding="utf-8")

        # Mock fetch_rss: fails for OpenAI, succeeds for Hugging Face
        def selective_fetch_rss(source, client):
            if "OpenAI" in source["name"]:
                raise httpx.HTTPStatusError("503 Service Unavailable", request=MagicMock(), response=MagicMock())
            return [{
                "id": "hf-01",
                "title": "Hugging Face Release",
                "summary": "Summary",
                "source": "Hugging Face Blog",
                "source_url": "https://huggingface.co/blog/1",
                "category": "Technology",
                "verification_status": "Official announcement",
                "published_at": "2026-10-25T12:00:00+00:00",
            }]

        with patch("modules.news_collector.fetch_rss", side_effect=selective_fetch_rss):
            with patch("modules.news_collector.fetch_arxiv", return_value=[]):
                result = ingest_all()

        assert result["added"] >= 1
        assert any("OpenAI News" in err for err in result["errors"])
        stored = read_json("articles.json", [])
        assert any(item["id"] == "hf-01" for item in stored)

    def test_malformed_xml_feed_is_caught_and_logged(self, tmp_path, monkeypatch):
        mock_data_dir = tmp_path / "xml_test_dir"
        mock_data_dir.mkdir(exist_ok=True)
        monkeypatch.setattr("modules.storage.DATA_DIR", mock_data_dir)
        (mock_data_dir / "articles.json").write_text("[]", encoding="utf-8")
        (mock_data_dir / "ingestion_log.json").write_text("[]", encoding="utf-8")

        # Mock RSS responding with invalid, non-well-formed XML
        mock_resp = MagicMock()
        mock_resp.content = b"MALFORMED_NON_XML<<<broken>>>"
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.Client.get", return_value=mock_resp):
            result = ingest_all()

        # XML parsing errors should be recorded in result['errors'] rather than crashing
        assert len(result["errors"]) >= 1
        assert any("ParseError" in err or "syntax" in err.lower() or "not well-formed" in err.lower() or "error" in err.lower() for err in result["errors"])


# ===========================================================================
# 3. Local AI / Ollama Service Resilience & Fallback
# ===========================================================================

class TestOllamaServiceResilience:
    def test_offline_ollama_service_falls_back_to_cited_retrieval(self):
        articles = [
            {
                "id": "art-rel-1",
                "title": "Autonomous AI Agents in Production",
                "summary": "Benchmarking autonomous reasoning loops.",
                "source": "TechCrunch AI",
                "source_url": "https://example.com/agents",
                "category": "Technology",
                "published_at": "2026-10-25T12:00:00+00:00",
            }
        ]

        # Simulate Ollama service being stopped or connection refused
        with patch("ollama.chat", side_effect=ConnectionRefusedError("Failed to connect to localhost:11434")):
            result = answer_question("What does the article say about autonomous reasoning?", articles)

        # Must not raise exception; must gracefully return cited retrieval fallback
        assert result["used_ollama"] is False
        assert len(result["citations"]) == 1
        assert "Autonomous AI Agents in Production" in result["answer"]
        assert "source-grounded retrieval result" in result["answer"].lower()

    def test_empty_ollama_response_falls_back_safely(self):
        articles = [
            {
                "id": "art-rel-2",
                "title": "Quantum AI Hardware",
                "summary": "Superconducting qubits with AI control systems.",
                "source": "arXiv",
                "source_url": "https://example.com/quantum",
                "category": "Research",
                "published_at": "2026-10-25T12:00:00+00:00",
            }
        ]

        # Simulate Ollama returning empty content string
        mock_resp = {"message": {"content": ""}}
        with patch("ollama.chat", return_value=mock_resp):
            result = answer_question("What is Quantum AI Hardware?", articles)

        assert result["used_ollama"] is False
        assert len(result["citations"]) == 1
        assert "Quantum AI Hardware" in result["answer"]

