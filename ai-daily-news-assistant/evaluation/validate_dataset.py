"""Validate fixture counts and essential evaluation contracts without dependencies."""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
EXPECTED = {
    "source_news_items.json": 100, "verified_article_summaries.json": 20,
    "rag_questions.json": 50, "user_interest_profiles.json": 20,
    "notification_scenarios.json": 30, "security_adversarial_cases.json": 20,
    "ui_workflows.json": 15,
}


def main() -> None:
    for filename, count in EXPECTED.items():
        records = json.loads((DATA / filename).read_text(encoding="utf-8"))
        assert len(records) == count, f"{filename}: expected {count}, got {len(records)}"
    source_items = json.loads((DATA / "source_news_items.json").read_text(encoding="utf-8"))
    assert sum(item["expected_action"] == "deduplicate" for item in source_items) == 10
    assert all(item["expected_article_ids"] for item in json.loads((DATA / "rag_questions.json").read_text(encoding="utf-8")))
    print("Evaluation dataset validation passed: 255 cases across seven datasets.")


if __name__ == "__main__":
    main()
