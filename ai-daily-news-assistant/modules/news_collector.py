"""Approved RSS/Atom ingestion: metadata and excerpts only, never page scraping."""
from __future__ import annotations

import hashlib
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode

import httpx

from modules.deduplication import is_duplicate
from modules.storage import read_json, write_json

ATOM = "{http://www.w3.org/2005/Atom}"
RSS_SOURCES = (
    {"name": "OpenAI News", "url": "https://openai.com/news/rss.xml", "category": "Company", "tier": "Official announcement"},
    {"name": "Hugging Face Blog", "url": "https://huggingface.co/blog/feed.xml", "category": "Technology", "tier": "Official announcement"},
    {"name": "TechCrunch AI", "url": "https://techcrunch.com/category/artificial-intelligence/feed/", "category": "Business", "tier": "Credible reporting"},
)
ARXIV_URL = "https://export.arxiv.org/api/query?" + urlencode({
    "search_query": "cat:cs.AI OR cat:cs.LG OR cat:cs.CL", "start": 0,
    "max_results": 15, "sortBy": "submittedDate", "sortOrder": "descending",
})


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(text or ""))).strip()


def _published(value: str | None) -> str:
    if not value:
        return datetime.now(timezone.utc).isoformat()
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc).isoformat()
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat()


def _text(node: ET.Element | None, tag: str) -> str:
    child = node.find(tag) if node is not None else None
    return _clean(child.text if child is not None else "")


def _id(source: str, url: str) -> str:
    return "live-" + hashlib.sha256(f"{source}:{url}".encode()).hexdigest()[:20]


def _article(title: str, summary: str, url: str, published: str, source: dict, *, updated: str | None = None, authors: list[str] | None = None) -> dict:
    return {
        "id": _id(source["name"], url), "title": _clean(title), "summary": _clean(summary)[:1200],
        "category": source["category"], "categories": [source["category"], "Artificial Intelligence"],
        "source": source["name"], "source_url": url, "verification_status": source["tier"],
        "published_at": _published(published), "authors": authors or [], "is_sample": False,
        # Only store a distinct update time when a feed entry explicitly supplies one.
        **({"source_updated_at": _published(updated)} if updated else {}),
    }


def fetch_rss(source: dict, client: httpx.Client) -> list[dict]:
    response = client.get(source["url"])
    response.raise_for_status()
    root = ET.fromstring(response.content)
    items = root.findall("./channel/item")
    articles: list[dict] = []
    for item in items[:20]:
        url = _text(item, "link") or _text(item, "guid")
        title = _text(item, "title")
        if title and url.startswith("http"):
            updated = _text(item, "updated") or _text(item, "{http://purl.org/dc/terms/}modified")
            articles.append(_article(title, _text(item, "description"), url, _text(item, "pubDate"), source, updated=updated))
    return articles


def fetch_arxiv(client: httpx.Client) -> list[dict]:
    response = client.get(ARXIV_URL)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    source = {"name": "arXiv", "category": "Research", "tier": "Original research preprint"}
    articles: list[dict] = []
    for entry in root.findall(f"{ATOM}entry"):
        link = next((node.attrib.get("href", "") for node in entry.findall(f"{ATOM}link") if node.attrib.get("rel", "alternate") == "alternate"), "")
        title = _text(entry, f"{ATOM}title")
        authors = [_text(author, f"{ATOM}name") for author in entry.findall(f"{ATOM}author")]
        if title and link:
            articles.append(_article(title, _text(entry, f"{ATOM}summary"), link, _text(entry, f"{ATOM}published"), source, updated=_text(entry, f"{ATOM}updated"), authors=authors))
    return articles


def ingest_all() -> dict:
    """Fetch current source metadata, preserving old records and reporting individual failures."""
    candidates: list[dict] = []
    errors: list[str] = []
    headers = {"User-Agent": "AI-Daily-News-Assistant/0.1 (local educational MVP)"}
    with httpx.Client(timeout=20, follow_redirects=True, headers=headers) as client:
        for source in RSS_SOURCES:
            try:
                candidates.extend(fetch_rss(source, client))
            except (httpx.HTTPError, ET.ParseError) as error:
                errors.append(f"{source['name']}: {error}")
        try:
            candidates.extend(fetch_arxiv(client))
        except (httpx.HTTPError, ET.ParseError) as error:
            errors.append(f"arXiv: {error}")
    stored = read_json("articles.json", [])
    added = 0
    for candidate in candidates:
        if not is_duplicate(candidate, stored):
            stored.append(candidate)
            added += 1
    stored.sort(key=lambda item: item.get("published_at", ""), reverse=True)
    write_json("articles.json", stored)
    log = read_json("ingestion_log.json", [])
    log.append({"ran_at": datetime.now(timezone.utc).isoformat(), "fetched": len(candidates), "added": added, "errors": errors})
    write_json("ingestion_log.json", log[-100:])
    return {"fetched": len(candidates), "added": added, "errors": errors}

