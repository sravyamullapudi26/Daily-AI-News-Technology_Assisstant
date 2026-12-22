"""Comprehensive Data Quality Audit Tool for AI Daily News Assistant.

Audits:
1. Schema integrity via Pydantic v2 (checking 'id', 'title', 'url', 'published_at',
   'source', 'summary', and 'tags', with repository field mappings).
2. URL validity and duplicate detection (canonical URL matching and fuzzy title matching).
3. Payload cleanliness (remnant HTML tags/entities, raw Markdown leaks, truncated strings,
   non-UTF8/mojibake characters).
4. ChromaDB collection metadata and document payload audit.
5. Whole-project dataset audit (data/articles.json, users.json, chat_history.json,
   ingestion_log.json, and evaluation/data/*.json).
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field, field_validator


# =====================================================================
# Severity and Issue Representation
# =====================================================================

class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass
class QualityIssue:
    category: str
    severity: Severity
    record_id: str
    field_name: str
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class AuditReport:
    target: str
    total_records: int
    issues: list[QualityIssue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add_issue(
        self,
        category: str,
        severity: Severity,
        record_id: str,
        field_name: str,
        message: str,
        snippet: str = "",
    ) -> None:
        self.issues.append(
            QualityIssue(
                category=category,
                severity=severity,
                record_id=str(record_id),
                field_name=field_name,
                message=message,
                snippet=snippet[:120] if snippet else "",
            )
        )

    @property
    def has_errors(self) -> bool:
        return any(i.severity in (Severity.CRITICAL, Severity.ERROR) for i in self.issues)

    def count_by_severity(self) -> dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for i in self.issues:
            counts[i.severity.value] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_records": self.total_records,
            "counts": self.count_by_severity(),
            "stats": self.stats,
            "issues": [i.to_dict() for i in self.issues],
        }


# =====================================================================
# Pydantic Schemas for Data Validation
# =====================================================================

def _validate_non_empty_str(val: Any, field_name: str) -> str:
    if val is None:
        raise ValueError(f"'{field_name}' must not be null")
    if not isinstance(val, str):
        raise ValueError(f"'{field_name}' must be a string, got {type(val).__name__}")
    cleaned = val.strip()
    if not cleaned:
        raise ValueError(f"'{field_name}' must not be empty or whitespace only")
    return cleaned


class StrictArticleModel(BaseModel):
    """Strict schema required by task: non-null id, title, url, published_at, source, summary, tags."""
    id: str = Field(..., description="Unique record identifier")
    title: str = Field(..., description="Article title")
    url: str = Field(..., description="Article URL")
    published_at: str = Field(..., description="Publication timestamp")
    source: str = Field(..., description="Publisher name")
    summary: str = Field(..., description="Cleaned article text excerpt")
    tags: list[str] | str = Field(..., description="Topic tags")

    @field_validator("id", "title", "source", "summary")
    @classmethod
    def check_non_empty_strings(cls, v: Any, info) -> str:
        return _validate_non_empty_str(v, info.field_name)

    @field_validator("url")
    @classmethod
    def check_url_syntax(cls, v: Any) -> str:
        url = _validate_non_empty_str(v, "url")
        parts = urlsplit(url)
        if parts.scheme.lower() not in ("http", "https"):
            raise ValueError(f"Invalid URL scheme '{parts.scheme}', expected http/https")
        if not parts.netloc:
            raise ValueError("URL must have a valid domain host (netloc)")
        return url

    @field_validator("published_at")
    @classmethod
    def check_datetime(cls, v: Any) -> str:
        text = _validate_non_empty_str(v, "published_at")
        try:
            # Supports ISO 8601 with Z or offset
            datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as err:
            raise ValueError(f"Invalid ISO datetime: {err}")
        return text

    @field_validator("tags")
    @classmethod
    def check_tags(cls, v: Any) -> list[str] | str:
        if v is None:
            raise ValueError("'tags' must not be null")
        if isinstance(v, list):
            if not v:
                raise ValueError("'tags' list must not be empty")
            for item in v:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("All tags must be non-empty strings")
        elif isinstance(v, str):
            if not v.strip():
                raise ValueError("'tags' string must not be empty")
        else:
            raise ValueError(f"'tags' must be a list or string, got {type(v).__name__}")
        return v


class RepoArticleModel(BaseModel):
    """Repository schema for articles.json (accepting source_url and categories)."""
    id: str
    title: str
    summary: str
    source: str
    source_url: str | None = None
    url: str | None = None
    published_at: str
    category: str | None = None
    categories: list[str] | None = None
    tags: list[str] | str | None = None
    verification_status: str | None = None
    authors: list[str] = Field(default_factory=list)
    is_sample: bool = False

    @field_validator("id", "title", "source")
    @classmethod
    def validate_core_strings(cls, v: Any, info) -> str:
        return _validate_non_empty_str(v, info.field_name)

    def effective_url(self) -> str | None:
        return self.url or self.source_url

    def effective_tags(self) -> list[str]:
        if self.tags:
            return [self.tags] if isinstance(self.tags, str) else self.tags
        if self.categories:
            return self.categories
        if self.category:
            return [self.category]
        return []


class ChromaMetadataModel(BaseModel):
    """Validates metadata stored inside ChromaDB collections (primitive values only)."""
    title: str
    source: str
    published_at: str
    url: str | None = None
    source_url: str | None = None
    tags: str | None = None
    category: str | None = None
    verification_status: str | None = None


# =====================================================================
# Canonical URL and Duplicate Detection
# =====================================================================

TRACKING_QUERY_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "ref", "source", "fbclid", "gclid", "msclkid", "mc_cid", "mc_eid",
}


def canonicalize_url(url: str) -> str:
    """Canonicalize a URL: normalize scheme/host, strip default ports, tracking params, and fragments."""
    if not url or not isinstance(url, str):
        return ""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    # Strip default port numbers
    if (scheme == "http" and netloc.endswith(":80")) or (scheme == "https" and netloc.endswith(":443")):
        netloc = netloc.rsplit(":", 1)[0]
    # Normalize path: remove trailing slash, collapse consecutive slashes
    path = re.sub(r"/+", "/", parts.path).rstrip("/")
    if not path:
        path = "/"
    # Clean query parameters
    filtered_query = []
    if parts.query:
        for k, v in parse_qsl(parts.query, keep_blank_values=False):
            if k.lower() not in TRACKING_QUERY_PARAMS:
                filtered_query.append((k, v))
        filtered_query.sort()
    query = urlencode(filtered_query)
    # Strip fragment completely
    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_title(title: str) -> str:
    """Normalize title for fuzzy similarity matching."""
    if not title:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def calculate_title_similarity(t1: str, t2: str) -> float:
    """Compute normalized sequence similarity ratio between two titles."""
    n1, n2 = normalize_title(t1), normalize_title(t2)
    if not n1 or not n2:
        return 0.0
    if n1 == n2:
        return 1.0
    return difflib.SequenceMatcher(None, n1, n2).ratio()


# =====================================================================
# Payload Cleanliness Patterns and Checks
# =====================================================================

HTML_TAG_REGEX = re.compile(r"<\/?([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>", re.IGNORECASE)
HTML_ENTITY_REGEX = re.compile(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);")

# Detect unparsed markdown formatting in cleaned text
MARKDOWN_LINK_REGEX = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
MARKDOWN_IMAGE_REGEX = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
MARKDOWN_HEADER_REGEX = re.compile(r"(?m)^#{1,6}\s+\S+")
MARKDOWN_CODE_BLOCK_REGEX = re.compile(r"```[\s\S]*?```")
MARKDOWN_BOLD_ITALIC_REGEX = re.compile(r"(?:\*\*|__)[^*\n]+(?:\*\*|__)")

# Mojibake & Encoding issues
MOJIBAKE_PATTERNS = [
    re.compile(r"â€™|â€œ|â€|â€”|â€“|Â|Ã©|Ã¡|Ã³|Ã±|Ã¨|Ã§"),
    re.compile(r"\ufffd"),  # Unicode replacement character ''
]
CONTROL_CHARS_REGEX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Common dangling punctuation and cutoff indicators
DANGLING_SUFFIX_REGEX = re.compile(r"[,;:\-(/\\|]\s*$")
ELLIPSIS_SUFFIX_REGEX = re.compile(r"(?:\.{3,}|…)\s*$")


def check_payload_cleanliness(
    text: str, record_id: str, field_name: str, report: AuditReport
) -> None:
    """Inspect text payload for HTML remnants, Markdown leaks, truncation, and encoding issues."""
    if not text or not isinstance(text, str):
        return

    # 1. Remnant HTML tags
    html_match = HTML_TAG_REGEX.search(text)
    if html_match:
        report.add_issue(
            category="payload_cleanliness",
            severity=Severity.ERROR,
            record_id=record_id,
            field_name=field_name,
            message=f"Remnant HTML tag found: <{html_match.group(1)}>",
            snippet=html_match.group(0),
        )

    # 2. Unescaped HTML entities
    entity_match = HTML_ENTITY_REGEX.search(text)
    if entity_match:
        report.add_issue(
            category="payload_cleanliness",
            severity=Severity.WARNING,
            record_id=record_id,
            field_name=field_name,
            message=f"Unescaped HTML entity found: {entity_match.group(0)}",
            snippet=entity_match.group(0),
        )

    # 3. Raw Markdown leaks
    for label, pat in [
        ("Markdown link", MARKDOWN_LINK_REGEX),
        ("Markdown image", MARKDOWN_IMAGE_REGEX),
        ("Markdown header", MARKDOWN_HEADER_REGEX),
        ("Markdown code block", MARKDOWN_CODE_BLOCK_REGEX),
        ("Markdown bold/italic", MARKDOWN_BOLD_ITALIC_REGEX),
    ]:
        m = pat.search(text)
        if m:
            report.add_issue(
                category="payload_cleanliness",
                severity=Severity.WARNING,
                record_id=record_id,
                field_name=field_name,
                message=f"Unparsed {label} found",
                snippet=m.group(0),
            )

    # 4. Truncated strings
    if ELLIPSIS_SUFFIX_REGEX.search(text):
        report.add_issue(
            category="payload_cleanliness",
            severity=Severity.WARNING,
            record_id=record_id,
            field_name=field_name,
            message="Text ends with ellipsis indicating truncation",
            snippet=text[-40:],
        )
    elif DANGLING_SUFFIX_REGEX.search(text):
        report.add_issue(
            category="payload_cleanliness",
            severity=Severity.ERROR,
            record_id=record_id,
            field_name=field_name,
            message="Text cut off with trailing dangling punctuation",
            snippet=text[-40:],
        )
    else:
        # Check if text ends abruptly mid-sentence (no terminal punctuation)
        # and has significant length
        terminal_chars = ('.', '!', '?', '"', "'", '”', '’')
        last_char = text.rstrip()[-1] if text.rstrip() else ''
        if len(text) > 200 and last_char not in terminal_chars:
            report.add_issue(
                category="payload_cleanliness",
                severity=Severity.WARNING,
                record_id=record_id,
                field_name=field_name,
                message="Text appears truncated mid-sentence without terminal punctuation",
                snippet=text[-50:],
            )

    # 5. Non-UTF8, replacement characters, and Mojibake
    for pat in MOJIBAKE_PATTERNS:
        m = pat.search(text)
        if m:
            report.add_issue(
                category="payload_cleanliness",
                severity=Severity.ERROR,
                record_id=record_id,
                field_name=field_name,
                message=f"Encoding defect/mojibake detected ('{m.group(0)}')",
                snippet=m.group(0),
            )

    ctrl_match = CONTROL_CHARS_REGEX.search(text)
    if ctrl_match:
        report.add_issue(
            category="payload_cleanliness",
            severity=Severity.ERROR,
            record_id=record_id,
            field_name=field_name,
            message=f"Unprintable control character found (ASCII {ord(ctrl_match.group(0))})",
            snippet=repr(ctrl_match.group(0)),
        )


# =====================================================================
# Main Audit Function for Article Records
# =====================================================================

def audit_article_records(
    records: list[dict[str, Any]],
    source_name: str = "articles.json",
    schema_mode: str = "both",
    similarity_threshold: float = 0.85,
) -> AuditReport:
    """Run schema, URL/duplicate, and cleanliness audits over an article record list."""
    report = AuditReport(target=source_name, total_records=len(records))

    canonical_urls: dict[str, list[str]] = {}
    titles_map: list[tuple[str, str, str]] = []  # (id, raw_title, norm_title)

    for idx, raw in enumerate(records):
        rec_id = str(raw.get("id") or f"index-{idx}")

        # -------------------------------------------------------------
        # 1. Schema Integrity
        # -------------------------------------------------------------
        # Check strict schema ('id', 'title', 'url', 'published_at', 'source', 'summary', 'tags')
        if schema_mode in ("strict", "both"):
            try:
                StrictArticleModel.model_validate(raw)
            except Exception as e:
                # Capture missing or invalid fields
                if hasattr(e, "errors"):
                    for err in e.errors():
                        fld = ".".join(str(loc) for loc in err["loc"])
                        sev = Severity.ERROR if schema_mode == "strict" else Severity.INFO
                        report.add_issue(
                            category="schema_integrity",
                            severity=sev,
                            record_id=rec_id,
                            field_name=fld,
                            message=f"Strict schema: {err['msg']}",
                        )
                else:
                    report.add_issue(
                        category="schema_integrity",
                        severity=Severity.ERROR,
                        record_id=rec_id,
                        field_name="general",
                        message=f"Schema validation error: {e}",
                    )

        # Check repository schema
        if schema_mode in ("repo", "both"):
            try:
                RepoArticleModel.model_validate(raw)
            except Exception as e:
                if hasattr(e, "errors"):
                    for err in e.errors():
                        fld = ".".join(str(loc) for loc in err["loc"])
                        report.add_issue(
                            category="schema_integrity",
                            severity=Severity.ERROR,
                            record_id=rec_id,
                            field_name=fld,
                            message=f"Repository schema: {err['msg']}",
                        )

        # -------------------------------------------------------------
        # 2. URL Validity & Canonical Collection
        # -------------------------------------------------------------
        raw_url = raw.get("url") or raw.get("source_url")
        if not raw_url:
            report.add_issue(
                category="url_validity",
                severity=Severity.ERROR,
                record_id=rec_id,
                field_name="url/source_url",
                message="Missing URL in record",
            )
        else:
            parts = urlsplit(str(raw_url).strip())
            if parts.scheme.lower() not in ("http", "https"):
                report.add_issue(
                    category="url_validity",
                    severity=Severity.ERROR,
                    record_id=rec_id,
                    field_name="url",
                    message=f"Invalid URL scheme '{parts.scheme}'",
                    snippet=str(raw_url),
                )
            elif not parts.netloc:
                report.add_issue(
                    category="url_validity",
                    severity=Severity.ERROR,
                    record_id=rec_id,
                    field_name="url",
                    message="Malformed URL (missing host/netloc)",
                    snippet=str(raw_url),
                )
            else:
                canon = canonicalize_url(str(raw_url))
                canonical_urls.setdefault(canon, []).append(rec_id)

        # -------------------------------------------------------------
        # 3. Title Normalization & Collection
        # -------------------------------------------------------------
        raw_title = raw.get("title", "")
        if raw_title:
            norm_t = normalize_title(raw_title)
            titles_map.append((rec_id, raw_title, norm_t))

        # -------------------------------------------------------------
        # 4. Payload Cleanliness Checks
        # -------------------------------------------------------------
        check_payload_cleanliness(raw.get("title", ""), rec_id, "title", report)
        summary_val = str(raw.get("summary", "") or "")
        if not summary_val.strip():
            report.add_issue(
                category="payload_cleanliness",
                severity=Severity.WARNING,
                record_id=rec_id,
                field_name="summary",
                message="Source feed entry provided empty summary excerpt",
            )
        else:
            check_payload_cleanliness(summary_val, rec_id, "summary", report)

    # -----------------------------------------------------------------
    # Duplicate Analysis
    # -----------------------------------------------------------------
    # A. Exact Canonical URL duplicates
    exact_url_dupes = 0
    for canon_url, ids in canonical_urls.items():
        if len(ids) > 1:
            exact_url_dupes += 1
            report.add_issue(
                category="duplicate_detection",
                severity=Severity.ERROR,
                record_id=",".join(ids),
                field_name="url",
                message=f"Duplicate canonical URL shared by {len(ids)} records ({', '.join(ids)})",
                snippet=canon_url,
            )

    # B. Fuzzy Title duplicates
    fuzzy_title_dupes = 0
    num_titles = len(titles_map)
    for i in range(num_titles):
        id_i, title_i, norm_i = titles_map[i]
        for j in range(i + 1, num_titles):
            id_j, title_j, norm_j = titles_map[j]
            if norm_i == norm_j:
                fuzzy_title_dupes += 1
                report.add_issue(
                    category="duplicate_detection",
                    severity=Severity.ERROR,
                    record_id=f"{id_i},{id_j}",
                    field_name="title",
                    message=f"Exact normalized title duplicate between '{id_i}' and '{id_j}'",
                    snippet=title_i,
                )
            else:
                sim = calculate_title_similarity(norm_i, norm_j)
                if sim >= similarity_threshold:
                    fuzzy_title_dupes += 1
                    report.add_issue(
                        category="duplicate_detection",
                        severity=Severity.WARNING,
                        record_id=f"{id_i},{id_j}",
                        field_name="title",
                        message=f"Fuzzy title match ({sim:.1%} similarity) between '{id_i}' and '{id_j}'",
                        snippet=f"'{title_i}' vs '{title_j}'",
                    )

    report.stats = {
        "distinct_canonical_urls": len(canonical_urls),
        "exact_url_duplicate_groups": exact_url_dupes,
        "fuzzy_title_duplicate_pairs": fuzzy_title_dupes,
    }
    return report


# =====================================================================
# ChromaDB Metadata Auditor
# =====================================================================

def audit_chromadb(
    persist_directory: Path | str | None = None,
    collection_name: str | None = None,
    client: Any = None,
) -> AuditReport:
    """Audit metadata schema and document payload cleanliness of ChromaDB collections."""
    report = AuditReport(target="ChromaDB", total_records=0)

    try:
        import chromadb
    except ImportError:
        report.add_issue(
            category="chromadb_audit",
            severity=Severity.WARNING,
            record_id="system",
            field_name="chromadb",
            message="ChromaDB library is not installed in the current environment",
        )
        return report

    try:
        if client is None:
            if persist_directory and Path(persist_directory).exists():
                client = chromadb.PersistentClient(path=str(persist_directory))
            else:
                report.stats["status"] = "No persistent ChromaDB directory specified or found"
                return report

        collections = client.list_collections()
        target_cols = [c for c in collections if not collection_name or c.name == collection_name]
        if not target_cols:
            report.stats["status"] = "No collections found in ChromaDB"
            return report

        total_docs = 0
        for col in target_cols:
            res = col.get(include=["metadatas", "documents"])
            ids = res.get("ids", [])
            docs = res.get("documents", [])
            metadatas = res.get("metadatas", [])
            total_docs += len(ids)

            for doc_id, doc_text, meta in zip(ids, docs, metadatas):
                meta = meta or {}
                # Verify metadata against ChromaMetadataModel
                try:
                    ChromaMetadataModel.model_validate(meta)
                except Exception as e:
                    if hasattr(e, "errors"):
                        for err in e.errors():
                            fld = ".".join(str(loc) for loc in err["loc"])
                            report.add_issue(
                                category="chromadb_schema",
                                severity=Severity.WARNING,
                                record_id=doc_id,
                                field_name=f"{col.name}.metadata.{fld}",
                                message=f"ChromaDB metadata issue: {err['msg']}",
                            )

                # Check document text payload cleanliness
                if doc_text:
                    check_payload_cleanliness(doc_text, doc_id, f"{col.name}.document", report)

        report.total_records = total_docs
        report.stats["collections_checked"] = [c.name for c in target_cols]

    except Exception as exc:
        report.add_issue(
            category="chromadb_audit",
            severity=Severity.ERROR,
            record_id="chromadb",
            field_name="connection",
            message=f"Error accessing ChromaDB: {exc}",
        )

    return report


# =====================================================================
# Whole Project Quality Auditor
# =====================================================================

def audit_whole_project(project_root: Path) -> dict[str, AuditReport]:
    """Execute comprehensive data quality tests on all data stores in the project."""
    reports: dict[str, AuditReport] = {}

    # 1. Articles JSON
    articles_file = project_root / "data" / "articles.json"
    if articles_file.exists():
        articles = json.loads(articles_file.read_text(encoding="utf-8"))
        reports["articles.json"] = audit_article_records(
            articles, source_name="data/articles.json", schema_mode="both"
        )
        

    # 2. Users JSON
    users_file = project_root / "data" / "users.json"
    if users_file.exists():
        users = json.loads(users_file.read_text(encoding="utf-8"))
        rep = AuditReport(target="data/users.json", total_records=len(users))
        seen_emails: set[str] = set()
        for u in users:
            uid = str(u.get("id", "missing"))
            if not u.get("email"):
                rep.add_issue("schema_integrity", Severity.ERROR, uid, "email", "Missing user email")
            elif u["email"].lower() in seen_emails:
                rep.add_issue("duplicate_detection", Severity.ERROR, uid, "email", f"Duplicate user email {u['email']}")
            else:
                seen_emails.add(u["email"].lower())

            if not u.get("password_hash") or not u["password_hash"].startswith("pbkdf2_sha256$"):
                rep.add_issue("security", Severity.ERROR, uid, "password_hash", "Invalid/unsupported password hash format")

            if not u.get("interests"):
                rep.add_issue("schema_integrity", Severity.WARNING, uid, "interests", "User has no selected interests")
        reports["users.json"] = rep

    # 3. Chat History JSON
    chat_file = project_root / "data" / "chat_history.json"
    if chat_file.exists():
        chats = json.loads(chat_file.read_text(encoding="utf-8"))
        rep = AuditReport(target="data/chat_history.json", total_records=len(chats))
        for idx, c in enumerate(chats):
            cid = f"chat-{idx}"
            if not c.get("question", "").strip():
                rep.add_issue("schema_integrity", Severity.ERROR, cid, "question", "Empty question recorded")
            if not c.get("answer", "").strip():
                rep.add_issue("schema_integrity", Severity.ERROR, cid, "answer", "Empty answer recorded")
            else:
                check_payload_cleanliness(c["answer"], cid, "answer", rep)
        reports["chat_history.json"] = rep

    # 4. Ingestion Log JSON
    log_file = project_root / "data" / "ingestion_log.json"
    if log_file.exists():
        logs = json.loads(log_file.read_text(encoding="utf-8"))
        rep = AuditReport(target="data/ingestion_log.json", total_records=len(logs))
        for idx, l in enumerate(logs):
            lid = f"log-{idx}"
            if not l.get("ran_at"):
                rep.add_issue("schema_integrity", Severity.ERROR, lid, "ran_at", "Missing ran_at timestamp")
            if l.get("fetched", 0) < 0 or l.get("added", 0) < 0:
                rep.add_issue("data_sanity", Severity.ERROR, lid, "counts", "Negative fetched or added count")
        reports["ingestion_log.json"] = rep

    # 5. ChromaDB Collections (check local persistence if present)
    chroma_dir = project_root / "data" / "chromadb"
    reports["ChromaDB"] = audit_chromadb(persist_directory=chroma_dir)

    # 6. Evaluation Datasets
    eval_dir = project_root / "evaluation" / "data"
    if eval_dir.exists():
        for fpath in eval_dir.glob("*.json"):
            loaded = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                # For dictionary configs or manifests, validate keys as a single record
                rep = AuditReport(target=f"evaluation/{fpath.name}", total_records=1)
                for key, val in loaded.items():
                    if val is None:
                        rep.add_issue("schema_integrity", Severity.WARNING, "root", key, f"Unexpected null in field '{key}'")
                reports[f"eval_{fpath.name}"] = rep
                continue

            items = loaded
            rep = AuditReport(target=f"evaluation/{fpath.name}", total_records=len(items))
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                iid = str(item.get("id") or f"case-{idx}")
                for key, val in item.items():
                    if val is None and key not in ("source_updated_at", "expected_duplicate_of"):
                        rep.add_issue("schema_integrity", Severity.WARNING, iid, key, f"Unexpected null in fixture field '{key}'")
                    if isinstance(val, str):
                        check_payload_cleanliness(val, iid, key, rep)
            reports[f"eval_{fpath.name}"] = rep

    return reports


# =====================================================================
# Console and Markdown Formatting
# =====================================================================

def format_console_report(reports: dict[str, AuditReport]) -> str:
    """Format audit results as a readable Markdown/console report."""
    lines: list[str] = []
    lines.append("# Data Quality Audit Report across Whole Project\n")
    lines.append(f"**Execution Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    lines.append("## Executive Summary\n")
    lines.append("| Dataset Target | Records | Critical | Errors | Warnings | Info | Status |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    overall_clean = True
    for name, r in reports.items():
        counts = r.count_by_severity()
        status = "PASSED" if not r.has_errors else "FAILED"
        if r.has_errors:
            overall_clean = False
        lines.append(
            f"| `{name}` | {r.total_records} | {counts['CRITICAL']} | {counts['ERROR']} | {counts['WARNING']} | {counts['INFO']} | **{status}** |"
        )

    lines.append(f"\n**Overall Audit Result:** {'PASSED' if overall_clean else 'ACTION REQUIRED'}\n")

    lines.append("## Detailed Findings by Target\n")
    for name, r in reports.items():
        if not r.issues:
            lines.append(f"### `{name}`\n")
            lines.append("No quality issues detected. All schema integrity and cleanliness checks passed.\n")
            continue

        lines.append(f"### `{name}` (Total Issues: {len(r.issues)})\n")
        if r.stats:
            lines.append(f"**Key Statistics:** {r.stats}\n")

        lines.append("| Severity | Category | Record ID | Field | Issue Description | Snippet |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for i in r.issues[:50]:  # Limit top 50 in table to avoid overflowing
            snippet_str = f"`{i.snippet}`" if i.snippet else "-"
            lines.append(
                f"| {i.severity.value} | {i.category} | `{i.record_id}` | `{i.field_name}` | {i.message} | {snippet_str} |"
            )
        if len(r.issues) > 50:
            lines.append(f"\n*(... truncated {len(r.issues) - 50} additional issues. Use JSON output for full list)*\n")
        lines.append("")

    return "\n".join(lines)


# =====================================================================
# CLI Entrypoint
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Data Quality Audit Tool for AI Daily News Assistant")
    parser.add_argument("--root", type=str, default=".", help="Project root directory")
    parser.add_argument("--target", choices=["articles", "chroma", "all"], default="all", help="Audit scope")
    parser.add_argument("--schema-mode", choices=["strict", "repo", "both"], default="both", help="Schema validation mode")
    parser.add_argument("--threshold", type=float, default=0.85, help="Fuzzy title duplicate similarity threshold")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    parser.add_argument("--output", type=str, help="Save report to file")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any errors or warnings occur")

    args = parser.parse_args()
    root = Path(args.root).resolve()

    if args.target == "articles":
        articles_file = root / "data" / "articles.json"
        data = json.loads(articles_file.read_text(encoding="utf-8")) if articles_file.exists() else []
        reports = {"articles.json": audit_article_records(data, schema_mode=args.schema_mode, similarity_threshold=args.threshold)}
    elif args.target == "chroma":
        reports = {"ChromaDB": audit_chromadb(persist_directory=root / "data" / "chromadb")}
    else:
        reports = audit_whole_project(root)

    if args.json:
        output_str = json.dumps({k: v.to_dict() for k, v in reports.items()}, indent=2)
    else:
        output_str = format_console_report(reports)

    print(output_str)

    if args.output:
        Path(args.output).write_text(output_str, encoding="utf-8")
        print(f"\nReport written to {args.output}")

    # Determine exit code
    has_errors = any(r.has_errors for r in reports.values())
    if args.strict:
        has_warnings = any(r.count_by_severity()["WARNING"] > 0 for r in reports.values())
        sys.exit(1 if has_errors or has_warnings else 0)
    else:
        sys.exit(1 if has_errors else 0)


if __name__ == "__main__":
    main()
