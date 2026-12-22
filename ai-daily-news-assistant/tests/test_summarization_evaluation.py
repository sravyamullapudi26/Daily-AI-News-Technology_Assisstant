"""Unit and functional tests for the LLM summarization evaluation framework."""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from evaluation.evaluate_summarization import (
    calculate_fact_coverage,
    calculate_rouge,
    detect_hallucinations,
    evaluate_summarization_dataset,
    format_evaluation_report,
    generate_summary,
    get_ngrams,
    lcs_length,
    tokenize,
)


def test_tokenize_basic():
    text = "OpenAI releases GPT-4o with multimodal features!"
    tokens = tokenize(text)
    assert tokens == ["openai", "releases", "gpt", "4o", "with", "multimodal", "features"]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("   !@#$%^&*()   ") == []


def test_get_ngrams():
    tokens = ["deep", "learning", "model", "benchmarks"]
    bigrams = get_ngrams(tokens, 2)
    assert bigrams == [
        ("deep", "learning"),
        ("learning", "model"),
        ("model", "benchmarks"),
    ]
    # Insufficient length returns empty list
    assert get_ngrams(["single"], 2) == []


def test_lcs_length():
    seq1 = ["the", "quick", "brown", "fox"]
    seq2 = ["the", "brown", "fox", "jumps"]
    # Common subsequence is ["the", "brown", "fox"] -> length 3
    assert lcs_length(seq1, seq2) == 3
    assert lcs_length([], ["a", "b"]) == 0
    assert lcs_length(["a", "b"], ["a", "b"]) == 2


def test_calculate_rouge_identical():
    text = "NVIDIA unveiled its next generation Blackwell GPU architecture."
    metrics = calculate_rouge(text, text)
    assert metrics["rouge_1"] == 1.0
    assert metrics["rouge_2"] == 1.0
    assert metrics["rouge_l"] == 1.0


def test_calculate_rouge_disjoint():
    ref = "Apple announced the iPhone 16."
    cand = "Quantum computing achieved major milestone."
    metrics = calculate_rouge(ref, cand)
    assert metrics["rouge_1"] == 0.0
    assert metrics["rouge_2"] == 0.0
    assert metrics["rouge_l"] == 0.0


def test_calculate_rouge_partial():
    ref = "OpenAI announced GPT-5 with reasoning capabilities."
    cand = "OpenAI announced GPT-5 with improved speed."
    metrics = calculate_rouge(ref, cand)
    assert metrics["rouge_1"] > 0.6
    assert metrics["rouge_2"] > 0.4
    assert metrics["rouge_l"] > 0.6


def test_calculate_rouge_empty_cases():
    metrics = calculate_rouge("", "Some text")
    assert metrics == {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}
    metrics = calculate_rouge("Some text", "")
    assert metrics == {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}


def test_calculate_fact_coverage():
    facts = [
        "OpenAI released custom GPTs for all users.",
        "The store allows sharing specialized assistants.",
    ]
    summary_good = "OpenAI released custom GPTs for users, and the store allows sharing assistants."
    coverage = calculate_fact_coverage(facts, summary_good)
    assert coverage >= 0.70

    summary_poor = "Google announced weather updates."
    low_coverage = calculate_fact_coverage(facts, summary_poor)
    assert low_coverage == 0.0


def test_detect_hallucinations_detected():
    unsupported = [
        "The model is free forever without limits",
        "It outperforms all humans on every test",
    ]
    summary_with_hallucination = (
        "OpenAI announced a new system, and the model is free forever without limits."
    )
    detected = detect_hallucinations(unsupported, summary_with_hallucination)
    assert len(detected) == 1
    assert "The model is free forever without limits" in detected


def test_detect_hallucinations_clean():
    unsupported = [
        "The company is shutting down operations",
        "The product was recalled due to defects",
    ]
    clean_summary = "OpenAI launched new enterprise features for corporate clients."
    detected = detect_hallucinations(unsupported, clean_summary)
    assert detected == []


def test_generate_summary_offline_fallback():
    facts = ["Fact one about AI.", "Fact two about agents."]
    summary, used_llm = generate_summary(facts, use_ollama=False)
    assert used_llm is False
    assert "Fact one about AI" in summary
    assert "Fact two about agents" in summary


def test_evaluate_summarization_dataset_offline(tmp_path: Path):
    # Create mini test dataset
    fixtures = [
        {
            "id": "eval_test_01",
            "source_facts": [
                "Anthropic launched Claude 3.5 Sonnet.",
                "It delivers superior coding performance.",
            ],
            "reference_summary": "Anthropic launched Claude 3.5 Sonnet, delivering superior coding performance.",
            "unsupported_claims": [
                "Claude is completely open-source under MIT license.",
                "Anthropic was acquired by Apple.",
            ],
        }
    ]
    temp_file = tmp_path / "test_summaries.json"
    temp_file.write_text(json.dumps(fixtures), encoding="utf-8")

    result = evaluate_summarization_dataset(dataset_path=temp_file, use_ollama=False)
    assert result["total_cases"] == 1
    assert result["passed_cases"] == 1
    assert result["hallucination_free_pct"] == 100.0
    assert result["metrics"]["avg_fact_coverage"] >= 0.8
    assert result["metrics"]["avg_rouge_l"] >= 0.7

    report = format_evaluation_report(result)
    assert "Executive Benchmark Metrics" in report
    assert "eval_test_01" in report
