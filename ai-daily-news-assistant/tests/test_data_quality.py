"""Test suite for data quality validation across the project."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from data_quality_audit import (
    AuditReport,
    ChromaMetadataModel,
    RepoArticleModel,
    Severity,
    StrictArticleModel,
    audit_article_records,
    audit_chromadb,
    audit_whole_project,
    calculate_title_similarity,
    canonicalize_url,
    check_payload_cleanliness,
    normalize_title,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# 1. Schema Integrity Tests (Pydantic v2)
# =====================================================================

class TestSchemaIntegrity:
    def test_strict_article_model_valid(self):
        valid_data = {
            "id": "art-001",
            "title": "Breakthrough in Reasoning Models",
            "url": "https://example.com/articles/reasoning",
            "published_at": "2026-10-25T12:00:00+00:00",
            "source": "TechCrunch AI",
            "summary": "Researchers announced a new architecture for verified reasoning chains.",
            "tags": ["AI", "Reasoning"],
        }
        model = StrictArticleModel.model_validate(valid_data)
        assert model.id == "art-001"
        assert model.url == "https://example.com/articles/reasoning"

    @pytest.mark.parametrize("missing_field", [
        "id", "title", "url", "published_at", "source", "summary", "tags"
    ])
    def test_strict_article_model_missing_field_raises(self, missing_field):
        data = {
            "id": "art-001",
            "title": "Test Title",
            "url": "https://example.com/test",
            "published_at": "2026-10-25T12:00:00Z",
            "source": "News Source",
            "summary": "Summary text here.",
            "tags": ["AI"],
        }
        del data[missing_field]
        with pytest.raises(ValidationError):
            StrictArticleModel.model_validate(data)

    @pytest.mark.parametrize("empty_field", [
        "id", "title", "url", "published_at", "source", "summary"
    ])
    def test_strict_article_model_empty_or_whitespace_raises(self, empty_field):
        data = {
            "id": "art-001",
            "title": "Test Title",
            "url": "https://example.com/test",
            "published_at": "2026-10-25T12:00:00Z",
            "source": "News Source",
            "summary": "Summary text here.",
            "tags": ["AI"],
        }
        data[empty_field] = "   "
        with pytest.raises(ValidationError):
            StrictArticleModel.model_validate(data)

    def test_strict_article_model_invalid_url_scheme(self):
        data = {
            "id": "art-001",
            "title": "Title",
            "url": "ftp://example.com/file",
            "published_at": "2026-10-25T12:00:00Z",
            "source": "Source",
            "summary": "Summary",
            "tags": ["AI"],
        }
        with pytest.raises(ValidationError, match="Invalid URL scheme"):
            StrictArticleModel.model_validate(data)

    def test_strict_article_model_invalid_iso_datetime(self):
        data = {
            "id": "art-001",
            "title": "Title",
            "url": "https://example.com/news",
            "published_at": "not-a-date",
            "source": "Source",
            "summary": "Summary",
            "tags": ["AI"],
        }
        with pytest.raises(ValidationError, match="Invalid ISO datetime"):
            StrictArticleModel.model_validate(data)

    def test_repo_article_model_validates_articles_json_format(self):
        articles_path = PROJECT_ROOT / "data" / "articles.json"
        if articles_path.exists():
            records = json.loads(articles_path.read_text(encoding="utf-8"))
            assert len(records) > 0
            for r in records:
                model = RepoArticleModel.model_validate(r)
                assert model.id
                assert model.title
                assert model.effective_url()
                assert len(model.effective_tags()) > 0


# =====================================================================
# 2. URL Validity & Canonical Duplicate Tests
# =====================================================================

class TestURLAndDuplicates:
    def test_canonicalize_url_strips_ports_tracking_and_fragments(self):
        raw = "https://EXAMPLE.com:443/news/ai-updates/?utm_source=twitter&ref=feed#section-2"
        canon = canonicalize_url(raw)
        assert canon == "https://example.com/news/ai-updates"

    def test_canonicalize_url_removes_trailing_slash(self):
        u1 = "https://techcrunch.com/article-name/"
        u2 = "https://techcrunch.com/article-name"
        assert canonicalize_url(u1) == canonicalize_url(u2)

    def test_exact_canonical_url_duplicate_detection(self):
        records = [
            {"id": "1", "title": "First", "url": "https://example.com/post/?utm_source=rss", "published_at": "2026-10-20T00:00:00Z", "source": "A", "summary": "One", "tags": ["AI"]},
            {"id": "2", "title": "Second", "url": "https://example.com/post/", "published_at": "2026-10-21T00:00:00Z", "source": "B", "summary": "Two", "tags": ["AI"]},
        ]
        report = audit_article_records(records, schema_mode="strict")
        dupe_issues = [i for i in report.issues if i.category == "duplicate_detection" and i.field_name == "url"]
        assert len(dupe_issues) == 1
        assert "Duplicate canonical URL" in dupe_issues[0].message
        assert "1, 2" in dupe_issues[0].message or "1,2" in dupe_issues[0].record_id

    def test_normalize_title(self):
        t1 = "Grok Releases the First 7 Minutes of Its ‘Odyssey’!"
        t2 = "grok releases the first 7 minutes of its odyssey"
        assert normalize_title(t1) == normalize_title(t2)

    def test_fuzzy_title_duplicate_detection(self):
        t1 = "OpenAI releases new fine-tuning features for GPT-4"
        t2 = "OpenAI releases new fine tuning features for GPT-4 model"
        sim = calculate_title_similarity(t1, t2)
        assert sim >= 0.85

        records = [
            {"id": "10", "title": t1, "url": "https://example.com/1", "published_at": "2026-10-20T00:00:00Z", "source": "A", "summary": "One", "tags": ["AI"]},
            {"id": "11", "title": t2, "url": "https://example.com/2", "published_at": "2026-10-21T00:00:00Z", "source": "B", "summary": "Two", "tags": ["AI"]},
        ]
        report = audit_article_records(records, schema_mode="strict", similarity_threshold=0.85)
        fuzzy_issues = [i for i in report.issues if i.category == "duplicate_detection" and "Fuzzy title match" in i.message]
        assert len(fuzzy_issues) == 1


# =====================================================================
# 3. Payload Cleanliness Tests
# =====================================================================

class TestPayloadCleanliness:
    def test_detects_remnant_html_tags(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("Clean paragraph <p>embedded HTML</p> end.", "id-1", "summary", report)
        issues = [i for i in report.issues if i.category == "payload_cleanliness" and "Remnant HTML" in i.message]
        assert len(issues) == 1

    def test_detects_unescaped_html_entities(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("Summary with &nbsp; and &quot; entities.", "id-2", "summary", report)
        issues = [i for i in report.issues if "HTML entity" in i.message]
        assert len(issues) >= 1

    def test_detects_raw_markdown_leaks(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("Check this [link](https://example.com) and **bold** text.", "id-3", "summary", report)
        issues = [i for i in report.issues if "Markdown" in i.message]
        assert len(issues) >= 2

    def test_detects_dangling_punctuation_truncation(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("The algorithm processes data through contractive residual dynamics, as a result,", "id-4", "summary", report)
        issues = [i for i in report.issues if "dangling punctuation" in i.message]
        assert len(issues) == 1

    def test_detects_ellipsis_truncation(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("The model demonstrates impressive capabilities...", "id-5", "summary", report)
        issues = [i for i in report.issues if "ellipsis" in i.message]
        assert len(issues) == 1

    def test_detects_mojibake_characters(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("This isâ€™t clean text with mojibake â€œquotesâ€.", "id-6", "summary", report)
        issues = [i for i in report.issues if "mojibake" in i.message]
        assert len(issues) >= 1

    def test_detects_unicode_replacement_char(self):
        report = AuditReport(target="test", total_records=1)
        check_payload_cleanliness("Faulty character here \ufffd in text.", "id-7", "summary", report)
        issues = [i for i in report.issues if "Encoding defect" in i.message]
        assert len(issues) == 1


# =====================================================================
# 4. ChromaDB Metadata Audit Tests
# =====================================================================

class TestChromaDBAudit:
    def test_chroma_metadata_model_valid(self):
        meta = {
            "title": "Title",
            "source": "TechCrunch AI",
            "published_at": "2026-10-25T00:00:00Z",
            "url": "https://example.com/art",
            "tags": "AI, ML",
        }
        model = ChromaMetadataModel.model_validate(meta)
        assert model.title == "Title"

    def test_audit_chromadb_with_in_memory_client(self):
        import chromadb
        from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

        class DummyEF(EmbeddingFunction[Documents]):
            def __init__(self):
                pass
            def __call__(self, input: Documents) -> Embeddings:
                return [[0.0] * 4 for _ in input]
            def name(self) -> str:
                return "dummy"

        client = chromadb.Client()
        col = client.get_or_create_collection("audit_test", embedding_function=DummyEF())
        col.add(
            ids=["doc-1"],
            documents=["Clean article excerpt."],
            metadatas=[{
                "title": "Chroma Article",
                "source": "OpenAI News",
                "published_at": "2026-10-26T00:00:00Z",
                "url": "https://openai.com/news/1",
                "tags": "AI",
            }],
        )
        report = audit_chromadb(client=client, collection_name="audit_test")
        assert report.total_records == 1
        assert not report.has_errors


# =====================================================================
# 5. Whole Project Audit Integration Test
# =====================================================================

class TestWholeProjectAudit:
    def test_audit_whole_project_runs_and_returns_reports(self):
        reports = audit_whole_project(PROJECT_ROOT)
        assert "articles.json" in reports
        assert "users.json" in reports
        assert "chat_history.json" in reports
        assert "ingestion_log.json" in reports
        assert "ChromaDB" in reports

        # Verify articles.json record count matches actual
        articles_report = reports["articles.json"]
        actual_articles_count = len(json.loads((PROJECT_ROOT / "data" / "articles.json").read_text(encoding="utf-8")))
        assert articles_report.total_records == actual_articles_count
        assert articles_report.stats["exact_url_duplicate_groups"] == 0
        assert articles_report.stats["fuzzy_title_duplicate_pairs"] == 0

        # Verify users.json validity
        users_report = reports["users.json"]
        assert not users_report.has_errors
