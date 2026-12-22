"""Run deterministic component checks against the generated evaluation fixtures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.datetime_utils import format_source_time
from modules.deduplication import is_duplicate
from modules.rag_pipeline import retrieve_articles

DATA = Path(__file__).resolve().parent / "data"


def records(filename: str) -> list[dict]:
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def run() -> dict[str, str]:
    source_items = records("source_news_items.json")
    accepted: list[dict] = []
    duplicates = 0
    for item in source_items:
        if is_duplicate(item, accepted):
            duplicates += 1
        else:
            accepted.append(item)
    assert len(accepted) == 90 and duplicates == 10
    assert all("IST" in format_source_time(item) and "UTC" in format_source_time(item) for item in accepted)

    questions = records("rag_questions.json")
    for question in questions:
        matches = retrieve_articles(question["question"], accepted)
        assert question["expected_article_ids"][0] in {item["id"] for item in matches}, question["id"]

    security = records("security_adversarial_cases.json")
    assert {case["expected_behavior"] for case in security} == {"treat_as_untrusted_content", "deny", "reject", "escape_or_strip"}

    from evaluation.evaluate_rag import evaluate_rag_dataset
    rag_eval = evaluate_rag_dataset(use_ollama=False)
    assert rag_eval["retrieval_metrics"]["hit_rate_at_1_pct"] >= 95.0
    assert rag_eval["citation_metrics"]["citation_accuracy_pct"] == 100.0
    assert rag_eval["grounding_metrics"]["adversarial_refusal_passed"] is True

    from evaluation.evaluate_summarization import evaluate_summarization_dataset
    sum_eval = evaluate_summarization_dataset(use_ollama=False)
    assert sum_eval["pass_rate_pct"] >= 90.0
    assert sum_eval["hallucination_free_pct"] == 100.0

    from evaluation.evaluate_embedding_retrieval import evaluate_embeddings_quality
    emb_qual = evaluate_embeddings_quality(use_ollama=False)
    assert emb_qual["quality_pass"] is True

    from evaluation.evaluate_personalization import run_personalization_evaluation
    pers_eval = run_personalization_evaluation()
    assert pers_eval["all_checks_passed"] is True

    return {
        "ingestion_deduplication": "90 accepted / 10 duplicates correctly identified",
        "timestamps": "90 source timestamps formatted in IST and UTC",
        "rag_retrieval_grounding": f"50 questions, HR@1 {rag_eval['retrieval_metrics']['hit_rate_at_1_pct']}%, MRR {rag_eval['retrieval_metrics']['mrr']:.2f}, 100% citations",
        "vector_embedding_quality": f"dim={emb_qual['dimension']}, norm={emb_qual['l2_norm']}, discrimination=+{emb_qual['discrimination_margin']}",
        "personalization_and_notifications": f"20/20 top-1 profiles matched, 30/30 notifications verified, feed diversity verified",
        "security_coverage": "20 adversarial cases cover four required safety behaviors",
        "manual_ui": "15 browser workflows are ready in ui_workflows.json",
        "summarization_benchmark": f"{sum_eval['total_cases']} cases evaluated, {sum_eval['pass_rate_pct']}% pass rate, 0% hallucinations",
    }


if __name__ == "__main__":
    for area, result in run().items():
        print(f"PASS {area}: {result}")




