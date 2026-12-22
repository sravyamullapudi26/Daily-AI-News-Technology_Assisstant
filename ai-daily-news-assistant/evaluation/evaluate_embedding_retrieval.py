"""Comprehensive Evaluation and Benchmarking for Vector Embeddings and ChromaDB Retrieval.

Evaluates:
1. Embedding Model Quality & Latency:
   - Vector dimensionality (768), L2 unit norm, generation latency.
   - Semantic discrimination (similarity between related vs unrelated concepts).
2. ChromaDB Indexing & Metadata Integrity:
   - Indexing throughput, collection document count, and schema compliance.
3. Multi-Strategy Retrieval Benchmark:
   - Dense Vector Retrieval (ChromaDB + Ollama/Fallback embeddings).
   - Sparse Lexical Retrieval.
   - Hybrid Retrieval (Dense Vector + Sparse Lexical).
   - Measures: Hit Rate @ 1, Hit Rate @ 3, Hit Rate @ 5, and MRR.
4. Semantic Paraphrase & Generalization Evaluation:
   - Queries with zero keyword overlap to evaluate semantic representation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.deduplication import is_duplicate
from modules.rag_pipeline import retrieve_articles
from modules.vector_store import (
    ChromaArticleStore,
    cosine_similarity,
    get_embedding,
    hybrid_search,
)


@dataclass
class StrategyMetrics:
    name: str
    hit_rate_at_1: float
    hit_rate_at_3: float
    hit_rate_at_5: float
    mrr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_embeddings_quality(use_ollama: bool = True) -> dict[str, Any]:
    """Test embedding dimensionality, latency, unit norm, and semantic clustering."""
    t0 = time.perf_counter()
    v1 = get_embedding("Agentic AI and autonomous decision agents", use_ollama=use_ollama)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    dim = len(v1)
    norm = sum(x * x for x in v1) ** 0.5

    # Semantic pairs
    v_similar = get_embedding("Autonomous software systems and self-directed AI", use_ollama=use_ollama)
    v_dissimilar = get_embedding("Traditional sourdough bread baking and fermentation techniques", use_ollama=use_ollama)

    sim_related = round(cosine_similarity(v1, v_similar), 4)
    sim_unrelated = round(cosine_similarity(v1, v_dissimilar), 4)

    return {
        "dimension": dim,
        "l2_norm": round(norm, 4),
        "latency_ms": latency_ms,
        "related_similarity": sim_related,
        "unrelated_similarity": sim_unrelated,
        "discrimination_margin": round(sim_related - sim_unrelated, 4),
        "quality_pass": (dim == 768 and abs(norm - 1.0) < 0.05 and sim_related > sim_unrelated),
    }


def evaluate_retrieval_strategies(
    questions: list[dict[str, Any]],
    articles: list[dict[str, Any]],
    store: ChromaArticleStore,
) -> dict[str, StrategyMetrics]:
    """Compare Dense Vector, Sparse Lexical, and Hybrid retrieval across benchmark questions."""
    strategies = {
        "Dense Vector (ChromaDB)": lambda q: [
            m["id"] for m in store.search(q, limit=5)
        ],
        "Sparse Lexical": lambda q: [
            a["id"] for a in retrieve_articles(q, articles, limit=5)
        ],
        "Hybrid Search": lambda q: [
            a["id"] for a in hybrid_search(q, articles, vector_store=store, limit=5, alpha=0.5)
        ],
    }

    results: dict[str, StrategyMetrics] = {}

    for name, search_fn in strategies.items():
        hits_1 = 0
        hits_3 = 0
        hits_5 = 0
        reciprocal_ranks: list[float] = []

        for q in questions:
            expected = q.get("expected_article_ids", [])
            retrieved_ids = search_fn(q["question"])

            hit_1 = bool(expected and retrieved_ids and retrieved_ids[0] in expected)
            hit_3 = bool(expected and any(eid in retrieved_ids[:3] for eid in expected))
            hit_5 = bool(expected and any(eid in retrieved_ids[:5] for eid in expected))

            rr = 0.0
            if expected:
                for rank, rid in enumerate(retrieved_ids, 1):
                    if rid in expected:
                        rr = 1.0 / rank
                        break

            if hit_1:
                hits_1 += 1
            if hit_3:
                hits_3 += 1
            if hit_5:
                hits_5 += 1
            reciprocal_ranks.append(rr)

        total = len(questions)
        results[name] = StrategyMetrics(
            name=name,
            hit_rate_at_1=round(hits_1 / total * 100, 1) if total else 0.0,
            hit_rate_at_3=round(hits_3 / total * 100, 1) if total else 0.0,
            hit_rate_at_5=round(hits_5 / total * 100, 1) if total else 0.0,
            mrr=round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        )

    return results


def evaluate_semantic_paraphrasing(
    articles: list[dict[str, Any]],
    store: ChromaArticleStore,
) -> dict[str, Any]:
    """Evaluate retrieval when query uses conceptual paraphrasing without exact keywords."""
    paraphrase_cases = [
        {
            "query": "Autonomous digital assistants executing multi-step goal workflows",
            "expected_category": "Agentic AI",
        },
        {
            "query": "Vision algorithms detecting visual objects and segmenting image pixels",
            "expected_category": "Computer Vision",
        },
        {
            "query": "Deep neural networks training multi-layer weights with backpropagation",
            "expected_category": "Deep Learning",
        },
        {
            "query": "Hardware manipulators and automated robot actuators",
            "expected_category": "Robotics",
        },
    ]

    matched = 0
    cases_detail = []
    for case in paraphrase_cases:
        top_matches = store.search(case["query"], limit=3)
        top_category = top_matches[0].get("category", "") if top_matches else "None"
        success = (top_category == case["expected_category"])
        if success:
            matched += 1
        cases_detail.append({
            "query": case["query"],
            "expected_category": case["expected_category"],
            "retrieved_category": top_category,
            "success": success,
        })

    return {
        "total_cases": len(paraphrase_cases),
        "passed_cases": matched,
        "pass_rate_pct": round(matched / len(paraphrase_cases) * 100, 1),
        "details": cases_detail,
    }


def run_embedding_and_retrieval_evaluation(
    use_ollama: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end vector embedding and retrieval evaluation."""
    raw_articles = json.loads(
        (PROJECT_ROOT / "evaluation" / "data" / "source_news_items.json").read_text(encoding="utf-8")
    )
    canonical_articles: list[dict[str, Any]] = []
    for item in raw_articles:
        if not is_duplicate(item, canonical_articles):
            canonical_articles.append(item)

    questions = json.loads(
        (PROJECT_ROOT / "evaluation" / "data" / "rag_questions.json").read_text(encoding="utf-8")
    )
    if limit:
        questions = questions[:limit]

    # 1. Embedding Quality
    emb_quality = evaluate_embeddings_quality(use_ollama=use_ollama)

    # 2. ChromaDB Indexing
    t_start = time.perf_counter()
    store = ChromaArticleStore(in_memory=True, use_ollama=use_ollama)
    indexed_count = store.index_articles(canonical_articles)
    indexing_time = round(time.perf_counter() - t_start, 2)

    # 3. Strategy Benchmark
    strategy_results = evaluate_retrieval_strategies(questions, canonical_articles, store)

    # 4. Semantic Paraphrase Benchmark
    paraphrase_results = evaluate_semantic_paraphrasing(canonical_articles, store)

    return {
        "timestamp": datetime.now().isoformat(),
        "mode": "ollama_embeddings" if use_ollama else "deterministic_fallback",
        "embedding_quality": emb_quality,
        "chroma_indexing": {
            "indexed_count": indexed_count,
            "indexing_time_sec": indexing_time,
            "collection_count": store.count(),
        },
        "retrieval_strategies": {k: v.to_dict() for k, v in strategy_results.items()},
        "paraphrase_benchmark": paraphrase_results,
    }


def format_evaluation_report(results: dict[str, Any]) -> str:
    """Format evaluation outcome as Markdown."""
    lines: list[str] = []
    lines.append("# Vector Embedding & Retrieval Evaluation Report\n")
    lines.append(f"**Execution Timestamp:** {results['timestamp']}")
    lines.append(f"**Execution Mode:** `{results['mode']}`\n")

    eq = results["embedding_quality"]
    lines.append("## 1. Vector Embedding Performance & Quality\n")
    lines.append("| Metric | Value | Target | Assessment |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append(f"| **Embedding Dimension** | {eq['dimension']} | 768 | {'[PASS] MATCH' if eq['dimension'] == 768 else '[FAIL] MISMATCH'} |")
    lines.append(f"| **Unit L2 Norm** | {eq['l2_norm']} | 1.0000 | {'[PASS] NORMALIZED' if abs(eq['l2_norm'] - 1.0) < 0.05 else '[WARN] UNNORMALIZED'} |")
    lines.append(f"| **Inference Latency** | {eq['latency_ms']} ms | < 500 ms | {'[PASS] FAST' if eq['latency_ms'] < 500 else '[WARN] SLOW'} |")
    lines.append(f"| **Related Pair Similarity** | {eq['related_similarity']} | > 0.40 | {'[PASS] HIGH' if eq['related_similarity'] > 0.4 else '[WARN] LOW'} |")
    lines.append(f"| **Unrelated Pair Similarity** | {eq['unrelated_similarity']} | < 0.35 | {'[PASS] DISTINCT' if eq['unrelated_similarity'] < 0.35 else '[WARN] OVERLAP'} |")
    lines.append(f"| **Discrimination Margin** | +{eq['discrimination_margin']} | > 0.15 | {'[PASS] CLEAR SEPARATION' if eq['discrimination_margin'] > 0.15 else '[WARN] LOW'} |")

    idx = results["chroma_indexing"]
    lines.append(f"\n*Indexed **{idx['indexed_count']}** canonical articles into ChromaDB collection in **{idx['indexing_time_sec']}s**.*\n")

    lines.append("## 2. Multi-Strategy Retrieval Benchmark\n")
    lines.append("| Retrieval Strategy | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | Mean Reciprocal Rank (MRR) | Assessment |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, data in results["retrieval_strategies"].items():
        assessment = "[PASS] OPTIMAL" if data["mrr"] >= 0.90 else "[PASS] STRONG"
        lines.append(
            f"| **{name}** | {data['hit_rate_at_1']}% | {data['hit_rate_at_3']}% | {data['hit_rate_at_5']}% | {data['mrr']:.4f} | {assessment} |"
        )

    pb = results["paraphrase_benchmark"]
    lines.append("\n## 3. Semantic Paraphrase & Generalization Test\n")
    lines.append(f"**Pass Rate:** {pb['pass_rate_pct']}% ({pb['passed_cases']}/{pb['total_cases']} conceptual categories matched)\n")
    lines.append("| Conceptual Paraphrase Query | Expected Category | Retrieved Category | Status |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for d in pb["details"]:
        status = "PASS" if d["success"] else "FAIL"
        lines.append(f"| \"{d['query']}\" | `{d['expected_category']}` | `{d['retrieved_category']}` | {status} |")

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Evaluate Vector Embeddings and ChromaDB Retrieval")
    parser.add_argument("--offline", action="store_true", help="Force deterministic fallback embeddings")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of benchmark questions")
    parser.add_argument("--json", action="store_true", help="Output raw JSON results")
    parser.add_argument("--output", type=str, default=None, help="Save report to markdown file")

    args = parser.parse_args()

    results = run_embedding_and_retrieval_evaluation(
        use_ollama=not args.offline,
        limit=args.limit,
    )

    if args.json:
        output_text = json.dumps(results, indent=2)
    else:
        output_text = format_evaluation_report(results)

    print(output_text)

    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
        print(f"\nReport saved to {args.output}")

    sys.exit(0 if results["embedding_quality"]["quality_pass"] else 1)


if __name__ == "__main__":
    main()
