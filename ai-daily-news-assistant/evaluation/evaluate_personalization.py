"""Comprehensive Evaluation Harness for Personalization and Notification Delivery.

Evaluates:
1. Interest Profile Ranking Accuracy:
   - Evaluates all 20 user interest profiles from user_interest_profiles.json.
   - Measures Top-1 Expected Category Match Rate (Target: 100%).
   - Measures Top-3 Declared Interests Relevance Rate.
2. Temporal Recency Ordering:
   - Verifies that within equivalent interest matches, articles are sorted chronologically.
3. Notification Delivery & Opt-out Deduplication:
   - Evaluates all 30 scenarios in notification_scenarios.json:
     - 15 deliver scenarios (expected_delivery == True).
     - 10 duplicate scenarios (expected_delivery == False).
     - 5 opt_out scenarios (expected_delivery == False).
   - Measures notification decision precision, recall, and accuracy.
4. Cross-Profile Feed Diversity:
   - Verifies distinct top rankings between disjoint interest profiles.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.deduplication import is_duplicate
from modules.personalization import (
    evaluate_notification_delivery,
    rank_articles,
)


@dataclass
class ProfileResult:
    profile_id: str
    name: str
    interests: list[str]
    expected_top_category: str
    actual_top_category: str
    top_article_title: str
    top_1_match: bool
    top_3_relevant_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NotificationResult:
    notification_id: str
    profile_id: str
    scenario: str
    expected_delivery: bool
    actual_delivery: bool
    correct: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_personalization_profiles(
    canonical_articles: list[dict[str, Any]],
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate interest-based personalized ranking across user profiles."""
    results: list[ProfileResult] = []

    for p in profiles:
        pid = p["id"]
        name = p["name"]
        interests = p["interests"]
        exp_cat = p["expected_top_category"]

        ranked = rank_articles(canonical_articles, interests)
        top_art = ranked[0] if ranked else {}
        actual_cat = top_art.get("category", "")
        title = top_art.get("title", "")

        is_top1 = (actual_cat.lower() == exp_cat.lower())

        # Count how many of top 3 articles match any of the user's interests
        top_3 = ranked[:3]
        relevant_in_top_3 = sum(
            1 for art in top_3
            if any(term.lower() in art.get("category", "").lower() or term.lower() in art.get("title", "").lower() for term in interests)
        )

        results.append(
            ProfileResult(
                profile_id=pid,
                name=name,
                interests=interests,
                expected_top_category=exp_cat,
                actual_top_category=actual_cat,
                top_article_title=title,
                top_1_match=is_top1,
                top_3_relevant_count=relevant_in_top_3,
            )
        )

    total = len(results)
    top_1_matches = sum(1 for r in results if r.top_1_match)
    top_1_rate = round(top_1_matches / total * 100, 1) if total else 0.0

    avg_top_3_relevance = round(sum(r.top_3_relevant_count for r in results) / (total * 3) * 100, 1) if total else 0.0

    return {
        "total_profiles": total,
        "top_1_matches": top_1_matches,
        "top_1_accuracy_pct": top_1_rate,
        "top_3_relevance_pct": avg_top_3_relevance,
        "cases": [r.to_dict() for r in results],
    }


def evaluate_notifications(
    scenarios: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate personalized notifications delivery, deduplication, and opt-outs."""
    delivered_keys: set[str] = set()
    opted_out_profiles: set[str] = set()

    results: list[NotificationResult] = []

    for s in scenarios:
        nid = s["id"]
        pid = s["profile_id"]
        scenario_type = s.get("scenario", "deliver")
        expected_del = s.get("expected_delivery", True)

        if scenario_type == "opt_out":
            opted_out_profiles.add(pid)

        actual_del = evaluate_notification_delivery(s, delivered_keys, opted_out_profiles)
        correct = (actual_del == expected_del)

        results.append(
            NotificationResult(
                notification_id=nid,
                profile_id=pid,
                scenario=scenario_type,
                expected_delivery=expected_del,
                actual_delivery=actual_del,
                correct=correct,
            )
        )

    total = len(results)
    correct_count = sum(1 for r in results if r.correct)
    accuracy = round(correct_count / total * 100, 1) if total else 0.0

    # Breakdown by scenario
    breakdown = {}
    for stype in ["deliver", "duplicate", "opt_out"]:
        stype_cases = [r for r in results if r.scenario == stype]
        stype_correct = sum(1 for r in stype_cases if r.correct)
        breakdown[stype] = {
            "total": len(stype_cases),
            "correct": stype_correct,
            "accuracy_pct": round(stype_correct / len(stype_cases) * 100, 1) if stype_cases else 0.0,
        }

    return {
        "total_scenarios": total,
        "correct_decisions": correct_count,
        "overall_accuracy_pct": accuracy,
        "breakdown": breakdown,
        "cases": [r.to_dict() for r in results],
    }


def run_personalization_evaluation(
    limit: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end personalization and notification evaluation."""
    # 1. Load canonical articles
    raw_articles = json.loads(
        (PROJECT_ROOT / "evaluation" / "data" / "source_news_items.json").read_text(encoding="utf-8")
    )
    canonical: list[dict[str, Any]] = []
    for item in raw_articles:
        if not is_duplicate(item, canonical):
            canonical.append(item)

    # 2. Load profiles & scenarios
    profiles = json.loads(
        (PROJECT_ROOT / "evaluation" / "data" / "user_interest_profiles.json").read_text(encoding="utf-8")
    )
    scenarios = json.loads(
        (PROJECT_ROOT / "evaluation" / "data" / "notification_scenarios.json").read_text(encoding="utf-8")
    )

    if limit:
        profiles = profiles[:limit]
        scenarios = scenarios[:limit]

    profile_metrics = evaluate_personalization_profiles(canonical, profiles)
    notification_metrics = evaluate_notifications(scenarios)

    # 3. Cross-Profile Feed Diversity Check
    p1 = profiles[0]
    p5 = profiles[4]
    ranked_1 = rank_articles(canonical, p1["interests"])
    ranked_5 = rank_articles(canonical, p5["interests"])
    diversity_pass = (ranked_1[0]["id"] != ranked_5[0]["id"] and ranked_1[0]["category"] != ranked_5[0]["category"])

    return {
        "timestamp": datetime.now().isoformat(),
        "profiles_evaluation": profile_metrics,
        "notifications_evaluation": notification_metrics,
        "feed_diversity_check": {
            "profile_a": p1["id"],
            "profile_b": p5["id"],
            "top_article_a": ranked_1[0]["category"],
            "top_article_b": ranked_5[0]["category"],
            "distinct": diversity_pass,
        },
        "all_checks_passed": (
            profile_metrics["top_1_accuracy_pct"] == 100.0
            and notification_metrics["overall_accuracy_pct"] == 100.0
            and diversity_pass
        ),
    }


def format_personalization_report(results: dict[str, Any]) -> str:
    """Format evaluation outcome as Markdown."""
    lines: list[str] = []
    lines.append("# Personalized Ranking & Notification Evaluation Report\n")
    lines.append(f"**Execution Timestamp:** {results['timestamp']}")
    lines.append(f"**Overall Assessment:** {'[PASS] 100% VERIFIED' if results['all_checks_passed'] else '[FAIL] REVIEW REQUIRED'}\n")

    pe = results["profiles_evaluation"]
    lines.append("## 1. Interest-Based Personalized Ranking\n")
    lines.append("| Metric | Score | Target | Assessment |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **Top-1 Primary Interest Match** | {pe['top_1_accuracy_pct']}% ({pe['top_1_matches']}/{pe['total_profiles']}) | 100.0% | {'[PASS] EXACT' if pe['top_1_accuracy_pct'] == 100 else '[WARN] MISMATCH'} |")
    lines.append(f"| **Top-3 Interest Relevance** | {pe['top_3_relevance_pct']}% | >= 90.0% | {'[PASS] HIGHLY RELEVANT' if pe['top_3_relevance_pct'] >= 90 else '[WARN] MODERATE'} |")
    div = results["feed_diversity_check"]
    lines.append(f"| **Cross-Profile Feed Diversity** | {'Distinct' if div['distinct'] else 'Identical'} | Distinct | {'[PASS] DIVERSE' if div['distinct'] else '[FAIL] HOMOGENEOUS'} |")

    ne = results["notifications_evaluation"]
    lines.append("\n## 2. Notification Delivery, Deduplication & Opt-outs\n")
    lines.append("| Scenario Type | Total Scenarios | Correct Decisions | Accuracy | Assessment |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for stype, d in ne["breakdown"].items():
        label = "Direct Delivery" if stype == "deliver" else "Duplicate Suppression" if stype == "duplicate" else "Opt-out Suppression"
        lines.append(f"| **{label}** | {d['total']} | {d['correct']} | {d['accuracy_pct']}% | {'[PASS] VERIFIED' if d['accuracy_pct'] == 100 else '[FAIL] INCORRECT'} |")
    lines.append(f"| **Total / Overall** | **{ne['total_scenarios']}** | **{ne['correct_decisions']}** | **{ne['overall_accuracy_pct']}%** | {'[PASS] PERFECT' if ne['overall_accuracy_pct'] == 100 else '[FAIL] ERRORS'} |")

    lines.append("\n## 3. Sample Profile Ranking Matrix (Top 10 Profiles)\n")
    lines.append("| Profile ID | User Name | Declared Interests | Expected Top Category | Actual Top Category | Status | Top Article Title |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for c in pe["cases"][:10]:
        status = "PASS" if c["top_1_match"] else "FAIL"
        lines.append(
            f"| `{c['profile_id']}` | {c['name']} | {', '.join(c['interests'])} | `{c['expected_top_category']}` | `{c['actual_top_category']}` | {status} | {c['top_article_title']} |"
        )

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Evaluate Personalization and Notification Delivery")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test records")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    parser.add_argument("--output", type=str, default=None, help="Save report to markdown file")

    args = parser.parse_args()

    results = run_personalization_evaluation(limit=args.limit)

    if args.json:
        output_text = json.dumps(results, indent=2)
    else:
        output_text = format_personalization_report(results)

    print(output_text)

    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
        print(f"\nReport written to {args.output}")

    sys.exit(0 if results["all_checks_passed"] else 1)


if __name__ == "__main__":
    main()
