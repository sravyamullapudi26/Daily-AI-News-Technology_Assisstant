"""Display source-provided timestamps without claiming unavailable update times."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


INDIA = ZoneInfo("Asia/Kolkata")


def parse_article_time(article: dict) -> datetime:
    """Extract and parse timezone-aware datetime for an article."""
    timestamp = article.get("source_updated_at") or article.get("published_at")
    if not timestamp:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        instant = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        return instant
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def sort_articles_by_date(articles: list[dict]) -> list[dict]:
    """Sort articles chronologically descending (latest publication date & time first)."""
    return sorted(articles, key=parse_article_time, reverse=True)


def format_source_time(article: dict) -> str:
    """Return a precise time and a truthful label for an article's source timestamp."""
    timestamp = article.get("source_updated_at") or article.get("published_at")
    if not timestamp:
        return "Original source date/time unavailable"
    try:
        instant = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
    except ValueError:
        return "Original source date/time unavailable"
    label = "Updated on original source" if article.get("source_updated_at") else "Published on original source"
    india_time = instant.astimezone(INDIA).strftime("%d %b %Y, %I:%M %p IST")
    utc_time = instant.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC")
    return f"{label}: {india_time} ({utc_time})"

