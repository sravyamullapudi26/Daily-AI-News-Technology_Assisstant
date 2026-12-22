"""Unit and functional tests for the RAG evaluation harness."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from evaluation.evaluate_rag import (
    calculate_grounding_score,
    content_tokens,
    evaluate_rag_dataset,
    format_rag_report,
    tokenize,
)


def test_tokenize_and_content_tokens():
    text = "What does update 1 say about Generative AI models?"
    tokens = tokenize(text)
    assert "generative" in tokens
    assert "models" in tokens

    clean = content_tokens(text)
    # Stop words like 'what', 'does', 'say', 'about' should be filtered
    assert "what" not in clean
    assert "generative" in clean
    assert "models" in clean


def test_calculate_grounding_score():
    context = [
        {
            "title": "Generative AI: controlled evaluation update 1",
            "summary": "Synthetic source excerpt 1 about Generative AI.",
            "category": "Generative AI",
        }
    ]
    answer_grounded = "Generative AI controlled update reports synthetic source excerpt."
    score = calculate_grounding_score(answer_grounded, context)
    assert score > 0.50

    answer_unrelated = "Quantum computers operate at absolute zero temperatures."
    low_score = calculate_grounding_score(answer_unrelated, context)
    assert low_score == 0.0


def test_calculate_grounding_score_empty():
    assert calculate_grounding_score("", []) == 0.0
    assert calculate_grounding_score("some answer", []) == 0.0
    assert calculate_grounding_score("", [{"title": "something"}]) == 0.0


def test_evaluate_rag_dataset_offline(tmp_path: Path):
    articles = [
        {
            "id": "source-001",
            "title": "Generative AI: controlled evaluation update 1",
            "summary": "Synthetic source excerpt 1 about Generative AI.",
            "source": "OpenAI News",
            "source_url": "https://evaluation.invalid/news/1",
            "category": "Generative AI",
            "published_at": "2026-10-20T11:00:00+00:00",
        }
    ]
    questions = [
        {
            "id": "rag-01",
            "question": "What does controlled evaluation update 1 say about Generative AI?",
            "expected_article_ids": ["source-001"],
            "must_cite": True,
            "expected_behavior": "grounded_answer",
        }
    ]

    a_path = tmp_path / "test_articles.json"
    q_path = tmp_path / "test_questions.json"
    a_path.write_text(json.dumps(articles), encoding="utf-8")
    q_path.write_text(json.dumps(questions), encoding="utf-8")

    results = evaluate_rag_dataset(
        questions_path=q_path,
        articles_path=a_path,
        use_ollama=False,
    )

    assert results["total_questions"] == 1
    assert results["retrieval_metrics"]["hit_rate_at_1_pct"] == 100.0
    assert results["retrieval_metrics"]["mrr"] == 1.0
    assert results["citation_metrics"]["citation_accuracy_pct"] == 100.0
    assert results["citation_metrics"]["hallucinated_citation_count"] == 0
    assert results["grounding_metrics"]["adversarial_refusal_passed"] is True
    assert results["overall_pass_rate_pct"] == 100.0

    report = format_rag_report(results)
    assert "RAG Retrieval & Grounding Evaluation Report" in report
    assert "Hit Rate @ 1" in report
    assert "rag-01" in report


def test_unanswerable_query_refusal_behavior():
    articles = [
        {
            "id": "source-001",
            "title": "Generative AI update",
            "summary": "Discussion on LLMs and agents.",
            "source": "OpenAI News",
            "source_url": "https://example.com/1",
            "category": "Generative AI",
            "published_at": "2026-10-20T11:00:00+00:00",
        }
    ]
    from modules.rag_pipeline import answer_question
    unrelated_query = "What do marine biologists say about coral reef bleaching?"
    res = answer_question(unrelated_query, articles)
    assert len(res["citations"]) == 0
    assert "could not find supporting material" in res["answer"].lower()


def test_retrieve_articles_with_article_id_returns_only_target_article():
    from modules.rag_pipeline import answer_question, retrieve_articles
    articles = [
        {"id": "art-1", "title": "Target AI Research Paper", "summary": "Study on diffusion architectures.", "category": "AI Research", "published_at": "2026-10-25T10:00:00Z"},
        {"id": "art-2", "title": "Other Random Article", "summary": "Also talks about AI and diffusion models.", "category": "AI Research", "published_at": "2026-10-24T10:00:00Z"},
        {"id": "art-3", "title": "Third Unrelated Paper", "summary": "General AI benchmarks.", "category": "AI Research", "published_at": "2026-10-23T10:00:00Z"},
    ]
    # When asking about art-1 with article_id specified, ONLY art-1 should be retrieved
    retrieved = retrieve_articles("What does the paper say about diffusion?", articles, article_id="art-1")
    assert len(retrieved) == 1
    assert retrieved[0]["id"] == "art-1"

    # answer_question must only cite art-1 and never expose other articles
    res = answer_question("What does the paper say about diffusion?", articles, article_id="art-1")
    assert len(res["citations"]) == 1
    assert res["citations"][0]["id"] == "art-1"
    assert "Other Random Article" not in res["answer"]
    assert "Third Unrelated Paper" not in res["answer"]


def test_retrieve_articles_excludes_peripheral_distractor_articles():
    from modules.rag_pipeline import retrieve_articles
    articles = [
        {"id": "art-azure", "title": "Microsoft discloses Azure revenue of $33.2 billion", "summary": "Azure cloud quarterly earnings surge.", "published_at": "2026-10-25T10:00:00Z"},
        {"id": "art-other-1", "title": "General Market Updates", "summary": "Mention of general tech revenue in passing.", "published_at": "2026-10-24T10:00:00Z"},
        {"id": "art-other-2", "title": "Startup Funding Round", "summary": "Seed revenue for startup.", "published_at": "2026-10-23T10:00:00Z"},
    ]
    # Specific query for Azure revenue should retrieve ONLY the Azure article, filtering out loosely matched distractors
    retrieved = retrieve_articles("What was Azure's quarterly revenue?", articles)
    assert len(retrieved) == 1
    assert retrieved[0]["id"] == "art-azure"


def test_answer_question_gives_concise_summary_in_3_to_6_lines_without_website_link():
    from modules.rag_pipeline import _fallback_answer, answer_question
    articles = [
        {
            "id": "art-web-01",
            "title": "Frontier AI Models Advance",
            "summary": "Detailed research on transformer scaling laws.",
            "source": "TechCrunch AI",
            "source_url": "https://techcrunch.com/2026/10/frontier-ai-models",
            "published_at": "2026-10-25T10:00:00Z",
        }
    ]
    res = answer_question("What is the study about?", articles, article_id="art-web-01")
    # Website links should not be present
    assert "http" not in res["answer"]
    assert "Website" not in res["answer"]
    # Answer should contain 3 to 6 lines
    lines = [l for l in res["answer"].splitlines() if l.strip()]
    assert 3 <= len(lines) <= 6
    assert "transformer" in res["answer"].lower()
    assert "scaling" in res["answer"].lower()

    # Fallback response also satisfies 3 to 6 lines without website link
    fallback_res = _fallback_answer(articles)
    assert "http" not in fallback_res
    fallback_lines = [l for l in fallback_res.splitlines() if l.strip()]
    assert 3 <= len(fallback_lines) <= 6


