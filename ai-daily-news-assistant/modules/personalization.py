"""Explainable local ranking and notification delivery for user interest profiles."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from modules.notifications import evaluate_notification_delivery


def rank_articles(
    articles: list[dict[str, Any]],
    interests: list[str],
) -> list[dict[str, Any]]:
    """Rank articles by weighted interest relevance and publication recency."""
    if not interests:
        return articles

    now = datetime.now(timezone.utc)
    num_interests = len(interests)

    def score(article: dict[str, Any]) -> tuple[float, float]:
        text = " ".join([
            str(article.get("title", "")),
            str(article.get("summary", "")),
            str(article.get("category", "")),
            " ".join(article.get("categories", [])),
        ]).lower()

        total_weight = 0.0
        for rank, term in enumerate(interests):
            # Primary interest has highest weight, secondary has lower weight
            weight = max(num_interests - rank, 1) * 2.0
            if term.lower() in text:
                total_weight += weight

        timestamp = article.get("published_at", "")
        try:
            age_hours = max(0.0, (now - datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))).total_seconds() / 3600.0)
        except Exception:
            age_hours = 9999.0

        return total_weight, -age_hours

    return sorted(articles, key=score, reverse=True)


__all__ = ["rank_articles", "evaluate_notification_delivery"]


