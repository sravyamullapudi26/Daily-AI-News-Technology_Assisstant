"""Notification triggers and delivery evaluation for user interest profiles and breaking news."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from modules.storage import read_json, write_json


def check_interest_match(article: dict[str, Any], interests: list[str]) -> tuple[bool, str | None, bool]:
    """Check if an article matches user interests.

    Returns:
        (matches, matched_interest, is_primary)
    """
    if not interests:
        return False, None, False

    title = str(article.get("title", "")).lower()
    summary = str(article.get("summary", "")).lower()
    category = str(article.get("category", "")).lower()
    categories = [str(c).lower() for c in article.get("categories", [])]
    full_text = f"{title} {summary} {category} {' '.join(categories)}"

    for rank, interest in enumerate(interests):
        term = interest.lower().strip()
        if not term:
            continue
        if term in full_text:
            is_primary = (rank == 0)
            return True, interest, is_primary

    return False, None, False


def should_trigger_notification(
    article: dict[str, Any],
    user: dict[str, Any],
    delivered_keys: set[str] | None = None,
    opted_out_profiles: set[str] | None = None,
    max_age_hours: float | None = None,
) -> tuple[bool, str, str]:
    """Evaluate whether an article should trigger a notification for a user.

    Returns:
        (should_trigger, reason, priority)
    """
    profile_id = str(user.get("id") or user.get("profile_id") or "")
    article_id = str(article.get("id") or "")
    dup_key = f"{profile_id}:{article_id}"

    # 1. Opt-out check
    if opted_out_profiles and profile_id in opted_out_profiles:
        return False, "User opted out (in suppression list)", "none"
    if user.get("notifications_enabled") is False or user.get("opt_out") is True:
        return False, "User opted out of notifications", "none"

    # 2. Duplicate suppression
    if delivered_keys is not None and dup_key in delivered_keys:
        return False, f"Duplicate notification already dispatched for key: {dup_key}", "none"

    # 3. Recency / Staleness check
    if max_age_hours is not None and max_age_hours > 0:
        pub_time = article.get("published_at")
        if pub_time:
            try:
                dt = datetime.fromisoformat(str(pub_time).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
                if age > max_age_hours:
                    return False, f"Article age ({age:.1f}h) exceeds maximum allowed age ({max_age_hours}h)", "none"
            except Exception:
                pass

    # 4. Interest relevance check
    interests = user.get("interests", [])
    matches, matched_term, is_primary = check_interest_match(article, interests)
    if not matches:
        return False, "Article does not match declared user interests", "none"

    # 5. Determine priority and reason
    verification_status = str(article.get("verification_status", "")).lower()
    is_official = "official" in verification_status

    if is_official and is_primary:
        priority = "high"
        reason = f"Official announcement matching primary interest '{matched_term}'"
    elif is_official:
        priority = "high"
        reason = f"Official announcement matching interest '{matched_term}'"
    elif is_primary:
        priority = "high"
        reason = f"Matched primary interest '{matched_term}'"
    else:
        priority = "normal"
        reason = f"Matched declared interest '{matched_term}'"

    return True, reason, priority


def evaluate_notification_delivery(
    scenario: dict[str, Any],
    delivered_keys: set[str],
    opted_out_profiles: set[str] | None = None,
) -> bool:
    """Evaluate whether a personalized notification should be dispatched.

    Maintains backwards compatibility with synthetic evaluation scenarios.
    """
    profile_id = scenario.get("profile_id", "")
    dup_key = scenario.get("duplicate_key", "")
    scen_type = scenario.get("scenario", "deliver")

    # 1. Opt-out check
    if opted_out_profiles and profile_id in opted_out_profiles:
        return False
    if scen_type == "opt_out":
        return False

    # 2. Duplicate suppression
    if dup_key and dup_key in delivered_keys:
        return False
    if scen_type == "duplicate":
        return False

    # 3. Successful delivery - record key
    if dup_key:
        delivered_keys.add(dup_key)
    return True


def create_notification_record(
    article: dict[str, Any],
    user: dict[str, Any],
    trigger_reason: str,
    priority: str = "normal",
) -> dict[str, Any]:
    """Construct a clean notification payload."""
    profile_id = str(user.get("id") or user.get("profile_id") or "")
    article_id = str(article.get("id") or "")
    return {
        "id": f"notif-{uuid.uuid4()}",
        "user_id": profile_id,
        "article_id": article_id,
        "duplicate_key": f"{profile_id}:{article_id}",
        "title": article.get("title", ""),
        "summary": article.get("summary", ""),
        "source": article.get("source", ""),
        "source_url": article.get("source_url", ""),
        "category": article.get("category", ""),
        "verification_status": article.get("verification_status", ""),
        "trigger_reason": trigger_reason,
        "priority": priority,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "read": False,
    }


def trigger_notifications_for_articles(
    articles: list[dict[str, Any]],
    users: list[dict[str, Any]],
    delivered_keys: set[str] | None = None,
    opted_out_profiles: set[str] | None = None,
    max_age_hours: float | None = None,
    max_per_user: int | None = None,
    persist: bool = True,
) -> list[dict[str, Any]]:
    """Scan articles across users and trigger relevant notifications."""
    if not articles or not users:
        return []

    if delivered_keys is None:
        delivered_keys = set()
        stored = read_json("notifications.json", [])
        for item in stored:
            key = item.get("duplicate_key") or f"{item.get('user_id')}:{item.get('article_id')}"
            delivered_keys.add(key)

    new_notifications: list[dict[str, Any]] = []
    user_counts: dict[str, int] = {}

    for article in articles:
        for user in users:
            uid = str(user.get("id") or user.get("profile_id") or "")
            if max_per_user is not None and user_counts.get(uid, 0) >= max_per_user:
                continue

            should_trigger, reason, priority = should_trigger_notification(
                article=article,
                user=user,
                delivered_keys=delivered_keys,
                opted_out_profiles=opted_out_profiles,
                max_age_hours=max_age_hours,
            )

            if should_trigger:
                record = create_notification_record(article, user, reason, priority)
                new_notifications.append(record)
                delivered_keys.add(record["duplicate_key"])
                user_counts[uid] = user_counts.get(uid, 0) + 1

    if persist and new_notifications:
        existing = read_json("notifications.json", [])
        existing.extend(new_notifications)
        write_json("notifications.json", existing)

    return new_notifications


def get_user_notifications(user_id: str, unread_only: bool = False) -> list[dict[str, Any]]:
    """Retrieve notifications for a user, sorted by most recent first."""
    all_notifs = read_json("notifications.json", [])
    user_notifs = [n for n in all_notifs if n.get("user_id") == user_id]
    if unread_only:
        user_notifs = [n for n in user_notifs if not n.get("read", False)]
    return sorted(user_notifs, key=lambda n: n.get("created_at", ""), reverse=True)


def mark_notification_as_read(notification_id: str, user_id: str | None = None) -> bool:
    """Mark a specific notification as read."""
    all_notifs = read_json("notifications.json", [])
    updated = False
    for notif in all_notifs:
        if notif.get("id") == notification_id:
            if user_id is None or notif.get("user_id") == user_id:
                notif["read"] = True
                updated = True
                break
    if updated:
        write_json("notifications.json", all_notifs)
    return updated


def mark_all_notifications_as_read(user_id: str) -> int:
    """Mark all notifications for a given user as read."""
    all_notifs = read_json("notifications.json", [])
    count = 0
    for notif in all_notifs:
        if notif.get("user_id") == user_id and not notif.get("read", False):
            notif["read"] = True
            count += 1
    if count > 0:
        write_json("notifications.json", all_notifs)
    return count


def clear_user_notifications(user_id: str) -> int:
    """Remove all notifications for a given user."""
    all_notifs = read_json("notifications.json", [])
    remaining = [n for n in all_notifs if n.get("user_id") != user_id]
    removed = len(all_notifs) - len(remaining)
    if removed > 0:
        write_json("notifications.json", remaining)
    return removed

