"""Comprehensive unit and integration tests for notification triggers and delivery."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import pytest

from modules.notifications import (
    check_interest_match,
    clear_user_notifications,
    create_notification_record,
    evaluate_notification_delivery,
    get_user_notifications,
    mark_all_notifications_as_read,
    mark_notification_as_read,
    should_trigger_notification,
    trigger_notifications_for_articles,
)
import modules.storage as storage

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Interest Matching Trigger Tests
# ---------------------------------------------------------------------------

def test_interest_match_on_primary_interest():
    article = {
        "id": "art-01",
        "title": "OpenAI Announces GPT-5 Frontier Architecture",
        "summary": "Deep dive into the new multimodal transformer.",
        "category": "Generative AI",
        "categories": ["Generative AI", "Deep Learning"],
    }
    user_interests = ["Generative AI", "Robotics"]
    matches, term, is_primary = check_interest_match(article, user_interests)
    assert matches is True
    assert term == "Generative AI"
    assert is_primary is True


def test_interest_match_on_secondary_interest():
    article = {
        "id": "art-02",
        "title": "New Quadruped Robot Navigates Rough Terrain",
        "summary": "Actuator advances in walking robots.",
        "category": "Robotics",
        "categories": ["Robotics", "Hardware"],
    }
    user_interests = ["Generative AI", "Robotics"]
    matches, term, is_primary = check_interest_match(article, user_interests)
    assert matches is True
    assert term == "Robotics"
    assert is_primary is False


def test_interest_match_in_summary_or_title_fallback():
    article = {
        "id": "art-03",
        "title": "Breakthrough in Natural Language Processing Systems",
        "summary": "Novel tokenization improves efficiency for NLP tasks.",
        "category": "Technology",
        "categories": ["General Tech"],
    }
    user_interests = ["Natural Language Processing"]
    matches, term, is_primary = check_interest_match(article, user_interests)
    assert matches is True
    assert term == "Natural Language Processing"
    assert is_primary is True


def test_no_interest_match_for_disjoint_topics():
    article = {
        "id": "art-04",
        "title": "Advances in Quantum Computing Cryogenics",
        "summary": "Superconducting qubits maintained at millikelvin temps.",
        "category": "Quantum",
        "categories": ["Physics", "Hardware"],
    }
    user_interests = ["Natural Language Processing", "Robotics"]
    matches, term, is_primary = check_interest_match(article, user_interests)
    assert matches is False
    assert term is None
    assert is_primary is False


def test_interest_match_case_insensitivity_and_whitespace():
    article = {
        "id": "art-05",
        "title": "AGENTIC AI Workflows in Production",
        "summary": "Autonomous agents cooperating in multi-agent environments.",
        "category": "agentic ai",
    }
    user_interests = ["   Agentic AI   "]
    matches, term, is_primary = check_interest_match(article, user_interests)
    assert matches is True
    assert term == "   Agentic AI   "


# ---------------------------------------------------------------------------
# 2. Trigger Decision & Priority Verification
# ---------------------------------------------------------------------------

def test_trigger_on_matching_article():
    article = {
        "id": "art-10",
        "title": "OpenAI Releases GPT-4o Mini",
        "summary": "Cost-efficient multimodal foundation model.",
        "category": "Generative AI",
        "verification_status": "Official announcement",
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    user = {
        "id": "user-01",
        "name": "Alice",
        "interests": ["Generative AI"],
        "notifications_enabled": True,
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is True
    assert "Official announcement" in reason
    assert priority == "high"


def test_trigger_priority_official_announcement_is_high():
    article = {
        "id": "art-11",
        "title": "Hugging Face Launches Open Model Hub Updates",
        "summary": "New evaluation metrics added.",
        "category": "Machine Learning",
        "verification_status": "Official announcement",
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    user = {
        "id": "user-02",
        "name": "Bob",
        "interests": ["AI Security", "Machine Learning"],  # Secondary match
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is True
    assert priority == "high"
    assert "Machine Learning" in reason


def test_trigger_priority_regular_article_is_normal():
    article = {
        "id": "art-12",
        "title": "Analysis of Recent ML Industry Trends",
        "summary": "Survey on venture funding in machine learning startups.",
        "category": "Machine Learning",
        "verification_status": "Credible reporting",
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    user = {
        "id": "user-03",
        "name": "Charlie",
        "interests": ["Robotics", "Machine Learning"],  # Secondary match
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is True
    assert priority == "normal"


def test_no_trigger_on_unrelated_article():
    article = {
        "id": "art-13",
        "title": "Autonomous Drone Fleet Completes Delivery Trial",
        "summary": "Drone logistics in urban environments.",
        "category": "Robotics",
        "verification_status": "Credible reporting",
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    user = {
        "id": "user-04",
        "name": "David",
        "interests": ["Generative AI", "LLMs"],
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is False
    assert "does not match" in reason
    assert priority == "none"


# ---------------------------------------------------------------------------
# 3. Trigger Suppression: Opt-Out & User Preferences
# ---------------------------------------------------------------------------

def test_trigger_suppression_when_user_disabled_notifications():
    article = {
        "id": "art-20",
        "title": "Major Breakthrough in Generative AI",
        "summary": "Exciting updates.",
        "category": "Generative AI",
        "verification_status": "Official announcement",
    }
    user = {
        "id": "user-opted-out",
        "name": "Eve",
        "interests": ["Generative AI"],
        "notifications_enabled": False,
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is False
    assert "opted out" in reason.lower()


def test_trigger_suppression_when_user_opt_out_flag_is_true():
    article = {
        "id": "art-21",
        "title": "Generative AI Advances",
        "summary": "Summary text.",
        "category": "Generative AI",
    }
    user = {
        "id": "user-opted-out-2",
        "interests": ["Generative AI"],
        "opt_out": True,
    }
    should_trigger, reason, priority = should_trigger_notification(article, user)
    assert should_trigger is False
    assert "opted out" in reason.lower()


def test_trigger_suppression_when_profile_in_opted_out_set():
    article = {
        "id": "art-22",
        "title": "Generative AI Model Update",
        "summary": "Summary text.",
        "category": "Generative AI",
    }
    user = {"id": "profile-special-optout", "interests": ["Generative AI"]}
    opted_out_set = {"profile-special-optout", "profile-other"}
    should_trigger, reason, _ = should_trigger_notification(
        article, user, opted_out_profiles=opted_out_set
    )
    assert should_trigger is False
    assert "suppression list" in reason.lower()


# ---------------------------------------------------------------------------
# 4. Trigger Suppression: Deduplication & Anti-Spam
# ---------------------------------------------------------------------------

def test_trigger_suppression_on_duplicate_delivery():
    article = {
        "id": "art-30",
        "title": "New Transformer Model Released",
        "summary": "Model details.",
        "category": "Generative AI",
    }
    user = {"id": "user-dedup", "interests": ["Generative AI"]}
    delivered_keys: set[str] = set()

    # First attempt: should trigger
    trigger_1, _, _ = should_trigger_notification(article, user, delivered_keys=delivered_keys)
    assert trigger_1 is True

    # Mark as delivered
    delivered_keys.add("user-dedup:art-30")

    # Second attempt: should be suppressed
    trigger_2, reason_2, _ = should_trigger_notification(article, user, delivered_keys=delivered_keys)
    assert trigger_2 is False
    assert "Duplicate notification already dispatched" in reason_2


def test_duplicate_suppression_is_per_user():
    article = {
        "id": "art-31",
        "title": "Shared High-Value AI News",
        "summary": "Important for multiple users.",
        "category": "Generative AI",
    }
    user_a = {"id": "user-a", "interests": ["Generative AI"]}
    user_b = {"id": "user-b", "interests": ["Generative AI"]}
    delivered_keys = {"user-a:art-31"}

    # User A is suppressed (already delivered)
    trigger_a, _, _ = should_trigger_notification(article, user_a, delivered_keys=delivered_keys)
    assert trigger_a is False

    # User B should trigger (not yet delivered to user B)
    trigger_b, _, _ = should_trigger_notification(article, user_b, delivered_keys=delivered_keys)
    assert trigger_b is True


# ---------------------------------------------------------------------------
# 5. Trigger Suppression: Recency & Stale News Filter
# ---------------------------------------------------------------------------

def test_trigger_fresh_article_within_max_age():
    now = datetime.now(timezone.utc)
    fresh_time = (now - timedelta(hours=3)).isoformat()
    article = {
        "id": "art-40",
        "title": "Fresh AI Research Paper",
        "summary": "Summary text.",
        "category": "AI Research",
        "published_at": fresh_time,
    }
    user = {"id": "user-recency", "interests": ["AI Research"]}
    should_trigger, _, _ = should_trigger_notification(article, user, max_age_hours=24.0)
    assert should_trigger is True


def test_trigger_suppression_on_stale_article():
    now = datetime.now(timezone.utc)
    stale_time = (now - timedelta(hours=96)).isoformat()  # 4 days ago
    article = {
        "id": "art-41",
        "title": "Ancient AI Announcement",
        "summary": "Outdated news item.",
        "category": "Generative AI",
        "published_at": stale_time,
    }
    user = {"id": "user-recency", "interests": ["Generative AI"]}
    should_trigger, reason, _ = should_trigger_notification(article, user, max_age_hours=48.0)
    assert should_trigger is False
    assert "exceeds maximum allowed age" in reason


# ---------------------------------------------------------------------------
# 6. Batch Notification Trigger Dispatcher
# ---------------------------------------------------------------------------

def test_trigger_notifications_for_articles_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    (tmp_path / "notifications.json").write_text("[]", encoding="utf-8")

    articles = [
        {
            "id": "art-b1",
            "title": "Robotics Hand Dexterity",
            "summary": "Hand dexterity breakthroughs.",
            "category": "Robotics",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        {
            "id": "art-b2",
            "title": "Large Language Models Reasoning",
            "summary": "Reasoning benchmark evaluation.",
            "category": "Large Language Models",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
    ]

    users = [
        {"id": "user-robo", "interests": ["Robotics"]},
        {"id": "user-llm", "interests": ["Large Language Models"]},
        {"id": "user-both", "interests": ["Robotics", "Large Language Models"]},
    ]

    dispatched = trigger_notifications_for_articles(articles, users, persist=True)

    # user-robo gets art-b1 (1)
    # user-llm gets art-b2 (1)
    # user-both gets art-b1 & art-b2 (2)
    # Total dispatched: 4
    assert len(dispatched) == 4

    user_robo_notifs = [n for n in dispatched if n["user_id"] == "user-robo"]
    assert len(user_robo_notifs) == 1
    assert user_robo_notifs[0]["article_id"] == "art-b1"

    user_llm_notifs = [n for n in dispatched if n["user_id"] == "user-llm"]
    assert len(user_llm_notifs) == 1
    assert user_llm_notifs[0]["article_id"] == "art-b2"

    user_both_notifs = [n for n in dispatched if n["user_id"] == "user-both"]
    assert len(user_both_notifs) == 2

    # Second pass: zero new notifications due to deduplication
    dispatched_2 = trigger_notifications_for_articles(articles, users, persist=True)
    assert len(dispatched_2) == 0


def test_batch_trigger_respects_max_per_user_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    (tmp_path / "notifications.json").write_text("[]", encoding="utf-8")

    articles = [
        {"id": f"art-rate-{i}", "title": f"Generative AI Update {i}", "category": "Generative AI"}
        for i in range(10)
    ]
    users = [{"id": "user-capped", "interests": ["Generative AI"]}]

    dispatched = trigger_notifications_for_articles(articles, users, max_per_user=3, persist=True)
    assert len(dispatched) == 3


# ---------------------------------------------------------------------------
# 7. Notification Storage & Read/Unread State Transitions
# ---------------------------------------------------------------------------

def test_notification_read_unread_and_clear_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    (tmp_path / "notifications.json").write_text("[]", encoding="utf-8")

    article = {
        "id": "art-life",
        "title": "State Transition Test",
        "summary": "Summary",
        "category": "AI Research",
    }
    user = {"id": "user-life", "interests": ["AI Research"]}

    # 1. Trigger
    created = trigger_notifications_for_articles([article], [user], persist=True)
    assert len(created) == 1
    notif_id = created[0]["id"]

    # 2. Verify initially unread
    unread = get_user_notifications("user-life", unread_only=True)
    assert len(unread) == 1
    assert unread[0]["read"] is False

    # 3. Mark single as read
    marked = mark_notification_as_read(notif_id, user_id="user-life")
    assert marked is True
    unread_after = get_user_notifications("user-life", unread_only=True)
    assert len(unread_after) == 0

    all_notifs = get_user_notifications("user-life", unread_only=False)
    assert len(all_notifs) == 1
    assert all_notifs[0]["read"] is True

    # 4. Trigger second notification
    article_2 = {"id": "art-life-2", "title": "Second Article", "category": "AI Research"}
    trigger_notifications_for_articles([article_2], [user], persist=True)

    # 5. Mark all as read
    assert len(get_user_notifications("user-life", unread_only=True)) == 1
    marked_count = mark_all_notifications_as_read("user-life")
    assert marked_count == 1
    assert len(get_user_notifications("user-life", unread_only=True)) == 0

    # 6. Clear user notifications
    cleared = clear_user_notifications("user-life")
    assert cleared == 2
    assert len(get_user_notifications("user-life")) == 0


# ---------------------------------------------------------------------------
# 8. Defensive Edge Cases & Malformed Data
# ---------------------------------------------------------------------------

def test_trigger_resilience_empty_or_missing_fields():
    # Empty article & empty user
    should_trigger, reason, priority = should_trigger_notification({}, {})
    assert should_trigger is False

    # Missing publication date doesn't crash recency filter
    article_no_date = {"id": "art-no-date", "title": "Generative AI", "category": "Generative AI"}
    user = {"id": "user-ok", "interests": ["Generative AI"]}
    should_trigger, _, _ = should_trigger_notification(article_no_date, user, max_age_hours=24.0)
    assert should_trigger is True

    # User with empty interests list
    user_no_interests = {"id": "user-empty", "interests": []}
    should_trigger, _, _ = should_trigger_notification(article_no_date, user_no_interests)
    assert should_trigger is False


# ---------------------------------------------------------------------------
# 9. Synthetic Benchmark Dataset Verification (30 Scenarios)
# ---------------------------------------------------------------------------

def test_synthetic_notification_scenarios_dataset():
    scenario_path = PROJECT_ROOT / "evaluation" / "data" / "notification_scenarios.json"
    scenarios = json.loads(scenario_path.read_text(encoding="utf-8"))

    delivered_keys: set[str] = set()
    opted_out_profiles: set[str] = set()
    results = []

    for s in scenarios:
        pid = s["profile_id"]
        scenario_type = s.get("scenario", "deliver")
        expected_delivery = s.get("expected_delivery", True)

        if scenario_type == "opt_out":
            opted_out_profiles.add(pid)

        actual_delivery = evaluate_notification_delivery(s, delivered_keys, opted_out_profiles)
        results.append(actual_delivery == expected_delivery)

    # Verify 100% pass across all 30 scenarios
    assert len(results) == 30
    assert all(results)
    assert sum(results) == 30

