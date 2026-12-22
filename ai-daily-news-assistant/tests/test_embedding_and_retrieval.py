"""Unit and integration tests for vector embeddings and ChromaDB retrieval."""
from __future__ import annotations

import math
from pathlib import Path
import pytest

from modules.vector_store import (
    ChromaArticleStore,
    cosine_similarity,
    get_embedding,
    hybrid_search,
    _deterministic_hash_vector,
)
from evaluation.evaluate_embedding_retrieval import (
    evaluate_embeddings_quality,
    evaluate_retrieval_strategies,
    evaluate_semantic_paraphrasing,
)


def test_deterministic_hash_vector():
    vec = _deterministic_hash_vector("Agentic AI and autonomous agents", dim=768)
    assert len(vec) == 768
    # L2 norm should be approximately 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-4

    # Empty text returns zero vector
    empty_vec = _deterministic_hash_vector("", dim=768)
    assert len(empty_vec) == 768
    assert all(x == 0.0 for x in empty_vec)


def test_get_embedding_offline():
    vec = get_embedding("Artificial Intelligence and Deep Learning", use_ollama=False)
    assert len(vec) == 768
    assert isinstance(vec[0], float)
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-4


def test_cosine_similarity():
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    v4 = [-1.0, 0.0, 0.0]

    assert math.isclose(cosine_similarity(v1, v2), 1.0, rel_tol=1e-5)
    assert math.isclose(cosine_similarity(v1, v3), 0.0, abs_tol=1e-5)
    assert math.isclose(cosine_similarity(v1, v4), -1.0, rel_tol=1e-5)
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_chroma_article_store_lifecycle():
    store = ChromaArticleStore(in_memory=True, use_ollama=False)
    assert store.count() == 0

    articles = [
        {
            "id": "art-001",
            "title": "Breakthrough in Agentic AI Systems",
            "summary": "Autonomous goal-seeking agents achieve new benchmark scores.",
            "source": "OpenAI News",
            "url": "https://example.com/agents",
            "category": "Agentic AI",
            "published_at": "2026-10-25T10:00:00Z",
            "verification_status": "Official announcement",
        },
        {
            "id": "art-002",
            "title": "Computer Vision Segmentation Models",
            "summary": "Real-time edge image segmentation on robotics hardware.",
            "source": "arXiv",
            "url": "https://example.com/vision",
            "category": "Computer Vision",
            "published_at": "2026-10-25T11:00:00Z",
            "verification_status": "Original research preprint",
        },
    ]

    indexed = store.index_articles(articles)
    assert indexed == 2
    assert store.count() == 2

    # Query matching Agentic AI
    matches = store.search("autonomous agents benchmark", limit=1)
    assert len(matches) == 1
    assert matches[0]["id"] == "art-001"
    assert matches[0]["title"] == "Breakthrough in Agentic AI Systems"
    assert "distance" in matches[0]
    assert "similarity_score" in matches[0]

    # Clear collection
    store.clear()
    assert store.count() == 0


def test_chroma_article_store_where_filter():
    store = ChromaArticleStore(in_memory=True, use_ollama=False)
    articles = [
        {
            "id": "art-001",
            "title": "Machine Learning Update",
            "summary": "ML pipelines and data processing.",
            "source": "TechCrunch AI",
            "category": "Machine Learning",
            "published_at": "2026-10-25T10:00:00Z",
        },
        {
            "id": "art-002",
            "title": "Machine Learning Research",
            "summary": "Theoretical ML bounds.",
            "source": "arXiv",
            "category": "Machine Learning",
            "published_at": "2026-10-25T11:00:00Z",
        },
    ]
    store.index_articles(articles)

    # Filter by source == 'arXiv'
    filtered = store.search("Machine Learning", limit=2, where={"source": "arXiv"})
    assert len(filtered) == 1
    assert filtered[0]["id"] == "art-002"


def test_hybrid_search():
    store = ChromaArticleStore(in_memory=True, use_ollama=False)
    articles = [
        {
            "id": "art-001",
            "title": "Generative AI Systems",
            "summary": "Exploring generative image synthesis and diffusion.",
            "source": "OpenAI News",
            "category": "Generative AI",
            "published_at": "2026-10-25T10:00:00Z",
        },
        {
            "id": "art-002",
            "title": "Robotics Navigation Algorithms",
            "summary": "Path planning for autonomous ground vehicles.",
            "source": "arXiv",
            "category": "Robotics",
            "published_at": "2026-10-25T11:00:00Z",
        },
    ]
    store.index_articles(articles)

    results = hybrid_search("generative diffusion synthesis", articles, vector_store=store, limit=1, alpha=0.5)
    assert len(results) == 1
    assert results[0]["id"] == "art-001"
    assert "hybrid_score" in results[0]
    assert "vector_similarity" in results[0]
    assert "lexical_overlap" in results[0]


def test_evaluate_embeddings_quality_offline():
    metrics = evaluate_embeddings_quality(use_ollama=False)
    assert metrics["dimension"] == 768
    assert abs(metrics["l2_norm"] - 1.0) < 0.05
    assert metrics["related_similarity"] > metrics["unrelated_similarity"]
    assert metrics["discrimination_margin"] > 0.0
    assert metrics["quality_pass"] is True


def test_evaluate_retrieval_strategies_offline():
    store = ChromaArticleStore(in_memory=True, use_ollama=False)
    articles = [
        {
            "id": "source-001",
            "title": "Generative AI: controlled evaluation update 1",
            "summary": "Synthetic source excerpt 1 about Generative AI.",
            "category": "Generative AI",
            "source": "OpenAI News",
            "published_at": "2026-10-25T10:00:00Z",
        }
    ]
    questions = [
        {
            "id": "rag-01",
            "question": "What does controlled evaluation update 1 say about Generative AI?",
            "expected_article_ids": ["source-001"],
        }
    ]
    store.index_articles(articles)
    strat_results = evaluate_retrieval_strategies(questions, articles, store)

    assert "Dense Vector (ChromaDB)" in strat_results
    assert "Sparse Lexical" in strat_results
    assert "Hybrid Search" in strat_results
    assert strat_results["Dense Vector (ChromaDB)"].hit_rate_at_1 == 100.0
    assert strat_results["Hybrid Search"].hit_rate_at_1 == 100.0
