"""Comprehensive test suite for news ingestion, feed parsing, deduplication, and resilience."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from modules.deduplication import canonical_url, is_duplicate, title_key
from modules.news_collector import (
    ARXIV_URL,
    RSS_SOURCES,
    _article,
    _clean,
    _id,
    _published,
    _text,
    fetch_arxiv,
    fetch_rss,
    ingest_all,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# Mock Payloads
# =====================================================================

MOCK_RSS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <title>AI News Feed</title>
    <link>https://example.com/news</link>
    <item>
      <title>Breakthrough in Reasoning &amp; Agents</title>
      <link>https://example.com/news/reasoning-agents</link>
      <description>&lt;p&gt;Researchers demonstrate &lt;b&gt;autonomous&lt;/b&gt; problem solving.&lt;/p&gt;</description>
      <pubDate>Sun, 25 Oct 2026 14:30:00 +0000</pubDate>
      <guid>https://example.com/news/reasoning-agents</guid>
    </item>
    <item>
      <title>Open-Weights Foundation Model v2</title>
      <guid>https://example.com/news/open-weights-v2</guid>
      <description>New open model weights released under Apache 2.0 license.</description>
      <pubDate>Mon, 26 Oct 2026 09:15:00 +0000</pubDate>
    </item>
  </channel>
</rss>
"""

MOCK_ARXIV_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>arXiv cs.AI Query</title>
  <entry>
    <id>http://arxiv.org/abs/2610.12345v1</id>
    <title> Scalable Alignment via Preference Optimization </title>
    <summary> We propose a new method for alignment without policy drift. </summary>
    <published>2026-10-25T18:00:00Z</published>
    <updated>2026-10-25T20:00:00Z</updated>
    <author><name>Alice Smith</name></author>
    <author><name>Bob Johnson</name></author>
    <link rel="alternate" type="text/html" href="https://arxiv.org/abs/2610.12345"/>
  </entry>
</feed>
"""


# =====================================================================
# 1. Text, Date, and ID Cleaning Tests
# =====================================================================

class TestNewsCollectorHelpers:
    def test_clean_unescapes_html_and_strips_tags(self):
        raw = "<p>OpenAI &amp; Hugging Face released a new tool.</p>"
        cleaned = _clean(raw)
        assert cleaned == "OpenAI & Hugging Face released a new tool."

    def test_clean_collapses_whitespace(self):
        raw = "Line 1 \n\n   with   spaces\t\nand tabs"
        assert _clean(raw) == "Line 1 with spaces and tabs"

    def test_clean_handles_none_and_empty(self):
        assert _clean(None) == ""
        assert _clean("") == ""

    def test_published_parses_rfc2822(self):
        raw = "Sun, 25 Oct 2026 21:31:16 +0000"
        iso = _published(raw)
        assert iso == "2026-10-25T21:31:16+00:00"

    def test_published_parses_iso_with_z(self):
        raw = "2026-10-25T14:10:00Z"
        iso = _published(raw)
        assert iso == "2026-10-25T14:10:00+00:00"

    def test_published_fallback_on_invalid_date(self):
        iso = _published("invalid-date-string")
        assert "+00:00" in iso or "Z" in iso
        # Must be valid ISO timestamp
        parsed = datetime.fromisoformat(iso)
        assert parsed.tzinfo == timezone.utc

    def test_id_deterministic_and_prefixed(self):
        id1 = _id("OpenAI News", "https://openai.com/news/update")
        id2 = _id("OpenAI News", "https://openai.com/news/update")
        id3 = _id("OpenAI News", "https://openai.com/news/different")

        assert id1 == id2
        assert id1 != id3
        assert id1.startswith("live-")
        assert len(id1) == 25  # "live-" (5) + 20 hex chars


# =====================================================================
# 2. RSS and arXiv Feed Parser Tests
# =====================================================================

class TestFeedParsers:
    def test_fetch_rss_parses_items_correctly(self):
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = MOCK_RSS_XML
        mock_response.raise_for_status = MagicMock()

        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = mock_response

        source_config = {
            "name": "TechCrunch AI",
            "url": "https://example.com/rss",
            "category": "Business",
            "tier": "Credible reporting",
        }

        articles = fetch_rss(source_config, mock_client)
        assert len(articles) == 2

        first = articles[0]
        assert first["title"] == "Breakthrough in Reasoning & Agents"
        assert first["source"] == "TechCrunch AI"
        assert first["source_url"] == "https://example.com/news/reasoning-agents"
        assert first["verification_status"] == "Credible reporting"
        assert first["summary"] == "Researchers demonstrate autonomous problem solving."
        assert first["published_at"] == "2026-10-25T14:30:00+00:00"

        second = articles[1]
        assert second["title"] == "Open-Weights Foundation Model v2"
        assert second["source_url"] == "https://example.com/news/open-weights-v2"

    def test_fetch_arxiv_parses_atom_entries_and_authors(self):
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.content = MOCK_ARXIV_XML
        mock_response.raise_for_status = MagicMock()

        mock_client = MagicMock(spec=httpx.Client)
        mock_client.get.return_value = mock_response

        articles = fetch_arxiv(mock_client)
        assert len(articles) == 1

        paper = articles[0]
        assert paper["title"] == "Scalable Alignment via Preference Optimization"
        assert paper["source"] == "arXiv"
        assert paper["verification_status"] == "Original research preprint"
        assert paper["source_url"] == "https://arxiv.org/abs/2610.12345"
        assert paper["authors"] == ["Alice Smith", "Bob Johnson"]
        assert paper["category"] == "Research"
        assert paper["source_updated_at"] == "2026-10-25T20:00:00+00:00"


# =====================================================================
# 3. Deduplication Logic Tests
# =====================================================================

class TestDeduplication:
    def test_canonical_url_matches_regardless_of_trailing_slash_or_case(self):
        u1 = "https://TECHCRUNCH.COM/ai-agents/"
        u2 = "https://techcrunch.com/ai-agents"
        assert canonical_url(u1) == canonical_url(u2)

    def test_title_key_normalizes_punctuation_and_casing(self):
        t1 = "OpenAI's New Reasoning Architecture (2026)!"
        t2 = "openai's: new reasoning architecture 2026"
        assert title_key(t1) == title_key(t2)

    def test_is_duplicate_identifies_matching_url(self):
        existing = [{"title": "Different Title", "source_url": "https://example.com/news/1"}]
        candidate = {"title": "New Headline", "source_url": "https://example.com/news/1/"}
        assert is_duplicate(candidate, existing)

    def test_is_duplicate_identifies_matching_title(self):
        existing = [{"title": "Grok Odyssey First 7 Minutes", "source_url": "https://example.com/a"}]
        candidate = {"title": "grok odyssey: first 7 minutes!", "source_url": "https://example.com/b"}
        assert is_duplicate(candidate, existing)

    def test_is_duplicate_accepts_distinct_article(self):
        existing = [{"title": "Title A", "source_url": "https://example.com/a"}]
        candidate = {"title": "Title B", "source_url": "https://example.com/b"}
        assert not is_duplicate(candidate, existing)


# =====================================================================
# 4. Ingestion Orchestration & Resilience Tests (ingest_all)
# =====================================================================

class TestIngestAll:
    def test_ingest_all_adds_new_records_and_updates_log(self, monkeypatch):
        stored_articles = []
        stored_logs = []

        def mock_read_json(filename, default=None):
            if filename == "articles.json":
                return list(stored_articles)
            if filename == "ingestion_log.json":
                return list(stored_logs)
            return default or []

        def mock_write_json(filename, data):
            if filename == "articles.json":
                stored_articles.clear()
                stored_articles.extend(data)
            elif filename == "ingestion_log.json":
                stored_logs.clear()
                stored_logs.extend(data)

        monkeypatch.setattr("modules.news_collector.read_json", mock_read_json)
        monkeypatch.setattr("modules.news_collector.write_json", mock_write_json)

        new_items = [
            {"id": "test-1", "title": "Headline 1", "source_url": "https://example.com/1", "published_at": "2026-10-25T10:00:00+00:00"},
            {"id": "test-2", "title": "Headline 2", "source_url": "https://example.com/2", "published_at": "2026-10-25T11:00:00+00:00"},
        ]

        monkeypatch.setattr("modules.news_collector.fetch_rss", lambda *_: new_items[:1])
        monkeypatch.setattr("modules.news_collector.fetch_arxiv", lambda *_: new_items[1:])

        # First run: should add both items
        result1 = ingest_all()
        assert result1["fetched"] == 4  # 3 RSS sources + 1 arXiv
        assert result1["added"] == 2
        assert len(result1["errors"]) == 0
        assert len(stored_articles) == 2
        assert len(stored_logs) == 1
        assert stored_logs[0]["added"] == 2

        # Second run with same items: idempotent, adds 0 new items
        result2 = ingest_all()
        assert result2["added"] == 0
        assert len(stored_articles) == 2
        assert len(stored_logs) == 2

    def test_ingest_all_resilient_to_partial_source_failures(self, monkeypatch):
        stored_articles = []
        stored_logs = []

        monkeypatch.setattr("modules.news_collector.read_json", lambda f, d=None: list(stored_articles) if f == "articles.json" else list(stored_logs))
        monkeypatch.setattr("modules.news_collector.write_json", lambda f, d: stored_articles.extend(d) if f == "articles.json" else stored_logs.extend(d))

        # Make fetch_rss fail for TechCrunch AI, succeed for others
        def mock_fetch_rss(source, client):
            if source["name"] == "TechCrunch AI":
                raise httpx.ConnectTimeout("Connection timed out to feed")
            return [{"id": f"id-{source['name']}", "title": f"Update from {source['name']}", "source_url": f"https://example.com/{source['name']}", "published_at": "2026-10-26T00:00:00Z"}]

        def mock_fetch_arxiv(client):
            raise httpx.HTTPStatusError("429 Too Many Requests", request=MagicMock(), response=MagicMock())

        monkeypatch.setattr("modules.news_collector.fetch_rss", mock_fetch_rss)
        monkeypatch.setattr("modules.news_collector.fetch_arxiv", mock_fetch_arxiv)

        result = ingest_all()
        # 2 successful RSS sources added
        assert result["added"] == 2
        # 2 failed sources caught and recorded
        assert len(result["errors"]) == 2
        assert any("TechCrunch AI" in e for e in result["errors"])
        assert any("arXiv" in e for e in result["errors"])
        # Ingestion continues without crashing


# =====================================================================
# 5. Synthetic Evaluation Dataset Ingestion Verification
# =====================================================================

class TestSyntheticDatasetIngestionContracts:
    def test_synthetic_source_news_items_deduplication_contract(self):
        source_items_file = PROJECT_ROOT / "evaluation" / "data" / "source_news_items.json"
        assert source_items_file.exists()

        source_items = json.loads(source_items_file.read_text(encoding="utf-8"))
        assert len(source_items) == 100

        # Exact contract: 10 items are marked expected_action == 'deduplicate'
        dedupe_expected = [item for item in source_items if item.get("expected_action") == "deduplicate"]
        assert len(dedupe_expected) == 10

        # Run items through is_duplicate simulator to verify contract
        accepted_records = []
        detected_duplicates = []
        for item in source_items:
            candidate = {
                "title": item["title"],
                "source_url": item["source_url"],
                "source": item["source"],
            }
            if is_duplicate(candidate, accepted_records):
                detected_duplicates.append(item)
            else:
                accepted_records.append(candidate)

        assert len(detected_duplicates) == 10
        assert len(accepted_records) == 90
