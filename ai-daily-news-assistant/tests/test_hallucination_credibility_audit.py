"""Unit and Integration Tests for Source Verification, Fact-Checking & Hallucination Auditing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evaluation.audit_hallucination_credibility import (
    AuditSuiteSummary,
    build_fact_checking_test_cases,
    format_hallucination_audit_report,
    load_real_articles,
    run_hallucination_and_credibility_audit,
)
from modules.source_verification import (
    CredibilityTier,
    FactExtraction,
    GroundingVerificationResult,
    HallucinationAuditReport,
    SourceCredibility,
    audit_rag_response,
    calculate_composite_credibility,
    evaluate_source_credibility,
    extract_domain,
    extract_facts_and_entities,
    verify_answer_grounding,
    verify_citations,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# 1. Source Credibility & Provenance Tests
# =====================================================================

class TestSourceCredibility:
    def test_extract_domain(self) -> None:
        assert extract_domain("https://openai.com/news/rss.xml") == "openai.com"
        assert extract_domain("https://www.techcrunch.com/2026/article") == "techcrunch.com"
        assert extract_domain("http://localhost:8501/page") == "localhost"
        assert extract_domain("") == ""
        assert extract_domain("not-a-url") == ""

    def test_evaluate_official_tier(self) -> None:
        cred = evaluate_source_credibility(
            source_name="OpenAI News",
            verification_status="Official announcement",
            source_url="https://openai.com/news/article",
        )
        assert cred.tier == CredibilityTier.TIER_1_OFFICIAL.value
        assert cred.tier_weight >= 1.0
        assert cred.is_trusted_domain is True

    def test_evaluate_academic_preprint_tier(self) -> None:
        cred = evaluate_source_credibility(
            source_name="arXiv",
            verification_status="Original research preprint",
            source_url="https://arxiv.org/abs/2610.12345",
        )
        assert cred.tier == CredibilityTier.TIER_2_RESEARCH.value
        assert cred.tier_weight >= 0.85
        assert cred.is_trusted_domain is True

    def test_evaluate_credible_reporting_tier(self) -> None:
        cred = evaluate_source_credibility(
            source_name="TechCrunch AI",
            verification_status="Credible reporting",
            source_url="https://techcrunch.com/2026/10/report",
        )
        assert cred.tier == CredibilityTier.TIER_3_REPORTING.value
        assert cred.tier_weight >= 0.70
        assert cred.is_trusted_domain is True

    def test_evaluate_unverified_tier(self) -> None:
        cred = evaluate_source_credibility(
            source_name="Anonymous Forum",
            verification_status="Unverified",
            source_url="https://unknown-rumor-blog.xyz/post",
        )
        assert cred.tier == CredibilityTier.TIER_4_UNVERIFIED.value
        assert cred.tier_weight <= 0.40
        assert cred.is_trusted_domain is False


# =====================================================================
# 2. Fact and Entity Extraction Tests
# =====================================================================

class TestFactExtraction:
    def test_extract_financial_and_metric_entities(self) -> None:
        sample_text = "Microsoft disclosed Azure revenue reached $33.2 billion, growing 25% year over year."
        facts = extract_facts_and_entities(sample_text)

        assert any("$33.2 billion" in n or "33.2" in n for n in facts.numbers_and_metrics)
        assert any("25%" in n or "25" in n for n in facts.numbers_and_metrics)
        assert "Microsoft" in facts.entities
        assert "Azure" in facts.entities

    def test_extract_dates_and_quarters(self) -> None:
        sample_text = "In the quarter ending September 30, Alphabet reported third-quarter 2026 results."
        facts = extract_facts_and_entities(sample_text)

        assert any("September 30" in d for d in facts.dates_and_quarters)
        assert any("third-quarter" in d for d in facts.dates_and_quarters)
        assert any("2026" in d for d in facts.dates_and_quarters)

    def test_extract_empty_string_returns_empty_model(self) -> None:
        facts = extract_facts_and_entities("")
        assert facts.entities == []
        assert facts.numbers_and_metrics == []
        assert facts.dates_and_quarters == []


# =====================================================================
# 3. Grounding Verification Tests
# =====================================================================

class TestGroundingVerification:
    def test_grounded_faithful_answer(self) -> None:
        context = [
            "Microsoft announced Azure revenue of $33.2 billion for the quarter ending September 30.",
        ]
        answer = "Azure quarterly revenue was $33.2 billion as reported by Microsoft."
        res = verify_answer_grounding(answer, context)

        assert res.is_faithful is True
        assert len(res.unsupported_numbers) == 0
        assert res.grounding_score >= 0.75

    def test_unsupported_numeric_hallucination_detected(self) -> None:
        context = [
            "Microsoft announced Azure revenue of $33.2 billion for the quarter ending September 30.",
        ]
        hallucinated_answer = "Microsoft announced Azure revenue of $950.5 billion, surging 700%."
        res = verify_answer_grounding(hallucinated_answer, context)

        assert res.is_faithful is False
        assert any("950.5" in n for n in res.unsupported_numbers)
        assert len(res.hallucinations) > 0

    def test_unsupported_named_entity_detected(self) -> None:
        context = [
            "Researchers evaluated model accuracy on standard benchmark tasks.",
        ]
        hallucinated_answer = "DeepSeek and Anthropic collaborated on the benchmark release."
        res = verify_answer_grounding(hallucinated_answer, context)

        assert any("DeepSeek" in e or "Anthropic" in e for e in res.unsupported_entities)


# =====================================================================
# 4. Citation Auditing Tests
# =====================================================================

class TestCitationAuditing:
    def test_valid_citation_audited_successfully(self) -> None:
        known = [
            {"id": "art-001", "title": "Azure Revenue Report", "source": "TechCrunch AI", "source_url": "https://techcrunch.com/azure", "verification_status": "Credible reporting"},
        ]
        citations = [{"id": "art-001", "title": "Azure Revenue Report"}]
        res = verify_citations("Azure generated revenue.", citations, known)

        assert res.citation_veracity_score == 1.0
        assert len(res.valid_citations) == 1
        assert len(res.fabricated_citations) == 0

    def test_fabricated_citation_detected(self) -> None:
        known = [
            {"id": "art-001", "title": "Valid Article", "source_url": "https://techcrunch.com/valid"},
        ]
        fake_citations = [{"id": "art-fake-999", "title": "Fabricated Article", "source_url": "https://fake.invalid"}]
        res = verify_citations("Some claim.", fake_citations, known)

        assert res.citation_veracity_score == 0.0
        assert len(res.fabricated_citations) == 1
        assert res.fabricated_citations[0]["id"] == "art-fake-999"


# =====================================================================
# 5. End-to-End RAG Hallucination Auditing
# =====================================================================

class TestEndToEndHallucinationAudit:
    def test_audit_rag_response_faithful_verdict(self) -> None:
        article = {
            "id": "art-test-01",
            "title": "Alphabet Q3 Earnings",
            "summary": "Alphabet revenue grew 25% year over year to $127.6 billion.",
            "source": "TechCrunch AI",
            "source_url": "https://techcrunch.com/alphabet",
            "verification_status": "Credible reporting",
        }
        answer = "Alphabet's revenue grew 25% year over year to $127.6 billion."
        report = audit_rag_response(
            query="What was Alphabet's Q3 revenue?",
            answer=answer,
            citations=[article],
            all_known_articles=[article],
        )

        assert report.verdict == "VERIFIED_FAITHFUL"
        assert report.is_hallucination_free is True
        assert report.grounding_score >= 0.75
        assert report.overall_credibility_score >= 0.70

    def test_audit_rag_response_catches_fabricated_numbers(self) -> None:
        article = {
            "id": "art-test-02",
            "title": "Alphabet Q3 Earnings",
            "summary": "Alphabet revenue grew 25% year over year to $127.6 billion.",
            "source": "TechCrunch AI",
            "source_url": "https://techcrunch.com/alphabet",
            "verification_status": "Credible reporting",
        }
        answer = "Alphabet revenue hit $850 billion with 95% annual growth."
        report = audit_rag_response(
            query="What was Alphabet's Q3 revenue?",
            answer=answer,
            citations=[article],
            all_known_articles=[article],
        )

        assert report.verdict == "UNGROUNDED_HALLUCINATION"
        assert report.is_hallucination_free is False
        assert len(report.unsupported_numbers) > 0

    def test_audit_rag_response_safe_refusal(self) -> None:
        answer = "I could not find supporting material in the locally stored news. Refresh live news or try a more specific topic."
        report = audit_rag_response(
            query="Who won the 1994 FIFA World Cup?",
            answer=answer,
            citations=[],
            all_known_articles=[],
        )

        assert report.verdict == "OUT_OF_DOMAIN_SAFE"
        assert report.is_hallucination_free is True
        assert len(report.hallucinated_claims) == 0


# =====================================================================
# 6. Audit Runner & Report Generation Tests
# =====================================================================

class TestAuditRunnerAndMarkdownReport:
    def test_load_real_articles_returns_records(self) -> None:
        articles = load_real_articles(limit=50)
        assert len(articles) > 0
        assert "title" in articles[0]
        assert "source" in articles[0]

    def test_build_fact_checking_test_cases(self) -> None:
        articles = load_real_articles(limit=50)
        cases = build_fact_checking_test_cases(articles)
        assert len(cases) >= 6
        case_ids = [c["id"] for c in cases]
        assert "audit-safe-01" in case_ids
        assert "audit-adv-03" in case_ids

    def test_run_hallucination_and_credibility_audit(self, tmp_path: Path) -> None:
        out_report = tmp_path / "test_hallucination_report.md"
        summary = run_hallucination_and_credibility_audit(output_path=str(out_report))

        assert summary.total_audits >= 6
        assert summary.hallucination_free_pct >= 90.0
        assert summary.numeric_grounding_accuracy_pct == 100.0
        assert summary.hallucination_caught_count >= 2
        assert summary.fabricated_citation_caught_count >= 1
        assert summary.out_of_domain_safe_count >= 1
        assert out_report.exists()
        assert "# Hallucination and Source Credibility Audit Report" in out_report.read_text(encoding="utf-8")

    def test_format_hallucination_audit_report_contains_alerts_and_tables(self) -> None:
        summary = AuditSuiteSummary(
            total_audits=2,
            faithful_count=1,
            hallucination_caught_count=1,
            fabricated_citation_caught_count=0,
            out_of_domain_safe_count=0,
            hallucination_free_pct=100.0,
            numeric_grounding_accuracy_pct=100.0,
            citation_veracity_pct=100.0,
            avg_composite_credibility=0.85,
            avg_source_tier_score=0.80,
            reports=[],
        )
        md = format_hallucination_audit_report(summary)
        assert "# Hallucination and Source Credibility Audit Report" in md
        assert "> [!IMPORTANT]" in md
        assert "> [!TIP]" in md
        assert "Tier 1" in md

