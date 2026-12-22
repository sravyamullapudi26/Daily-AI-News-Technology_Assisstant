"""Conservative deterministic duplicate detection for feed metadata."""
from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def is_duplicate(candidate: dict, existing: list[dict]) -> bool:
    candidate_url, candidate_title = canonical_url(candidate["source_url"]), title_key(candidate["title"])
    return any(
        canonical_url(item.get("source_url", "")) == candidate_url or title_key(item.get("title", "")) == candidate_title
        for item in existing
    )

