"""Unit and functional tests for personalization and notification delivery evaluation."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from modules.personalization import (
    evaluate_notification_delivery,
    rank_articles,
)
from evaluation.evaluate_personalization import (
    evaluate_notifications,
    evaluate_personalization_profiles,
    run_personalization_evaluation,
)


def test_rank_articles_weighted_primary_preference():
    articles = [
        {
            "id": "art-01",
            "title": "Robotics Update",
            "summary": "Recent advances in robot actuators.",
            "category": "Robotics",
            "published_at": "2026-10-25T12:00:00Z",
        },
        {
            "id": "art-02",
            "title": "AI Research Paper",
            "summary": "New foundational AI research theorem.",
            "category": "AI Research",
            "published_at": "2026-10-25T11:00:00Z",
        },
    ]

    # Primary interest is AI Research, secondary is Robotics
    # Even though art-01 is published 1 hour later, art-02 should rank #1 because it matches primary interest!
    ranked = rank_articles(articles, ["AI Research", "Robotics"])
    assert ranked[0]["id"] == "art-02"
    assert ranked[1]["id"] == "art-01"


def test_rank_articles_recency_tie_breaking():
    articles = [
        {
            "id": "art-01",
            "title": "Generative AI Model V1",
            "summary": "Older model release.",
            "category": "Generative AI",
            "published_at": "2026-10-24T10:00:00Z",
        },
        {
            "id": "art-02",
            "title": "Generative AI Model V2",
            "summary": "Newer model release.",
            "category": "Generative AI",
            "published_at": "2026-10-25T10:00:00Z",
        },
    ]

    ranked = rank_articles(articles, ["Generative AI"])
    assert ranked[0]["id"] == "art-02"
    assert ranked[1]["id"] == "art-01"


def test_rank_articles_empty_interests():
    articles = [{"id": "art-01", "title": "Test"}]
    ranked = rank_articles(articles, [])
    assert len(ranked) == 1
    assert ranked[0]["id"] == "art-01"


def test_evaluate_notification_delivery():
    delivered_keys: set[str] = set()
    opted_out_profiles = {"profile-99"}

    # 1. Normal delivery
    scen_deliver = {
        "profile_id": "profile-01",
        "duplicate_key": "profile-01:event-1",
        "scenario": "deliver",
    }
    assert evaluate_notification_delivery(scen_deliver, delivered_keys, opted_out_profiles) is True
    assert "profile-01:event-1" in delivered_keys

    # 2. Duplicate suppression
    scen_dup = {
        "profile_id": "profile-01",
        "duplicate_key": "profile-01:event-1",
        "scenario": "duplicate",
    }
    assert evaluate_notification_delivery(scen_dup, delivered_keys, opted_out_profiles) is False

    # 3. Opt-out suppression
    scen_opt = {
        "profile_id": "profile-99",
        "duplicate_key": "profile-99:event-5",
        "scenario": "deliver",
    }
    assert evaluate_notification_delivery(scen_opt, delivered_keys, opted_out_profiles) is False


def test_run_personalization_evaluation_dataset():
    results = run_personalization_evaluation()
    assert results["all_checks_passed"] is True
    assert results["profiles_evaluation"]["top_1_accuracy_pct"] == 100.0
    assert results["notifications_evaluation"]["overall_accuracy_pct"] == 100.0
    assert results["feed_diversity_check"]["distinct"] is True
