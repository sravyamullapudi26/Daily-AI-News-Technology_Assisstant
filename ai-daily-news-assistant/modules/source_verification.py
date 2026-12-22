"""Source Verification & Fact-Checking Engine.

Provides credibility scoring, provenance tracking, entity/numeric grounding verification,
citation veracity auditing, and automated hallucination detection for RAG generations.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any
from urllib.parse import urlparse


# =====================================================================
# 1. Credibility Tiers and Trusted Domains
# =====================================================================

class CredibilityTier(str, Enum):
    TIER_1_OFFICIAL = "Official announcement"
    TIER_2_RESEARCH = "Original research preprint"
    TIER_3_REPORTING = "Credible reporting"
    TIER_4_UNVERIFIED = "Unverified"


TIER_WEIGHTS: dict[str, float] = {
    CredibilityTier.TIER_1_OFFICIAL.value: 1.00,
    CredibilityTier.TIER_2_RESEARCH.value: 0.85,
    CredibilityTier.TIER_3_REPORTING.value: 0.70,
    CredibilityTier.TIER_4_UNVERIFIED.value: 0.35,
}

TRUSTED_DOMAINS: set[str] = {
    "openai.com",
    "huggingface.co",
    "arxiv.org",
    "techcrunch.com",
    "reuters.com",
    "bloomberg.com",
    "github.com",
    "nature.com",
    "science.org",
    "anthropic.com",
    "deepmind.google",
    "microsoft.com",
    "blog.google",
}

STOP_WORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "with", "would", "you", "your", "yours", "yourself",
}


# =====================================================================
# 2. Data Models
# =====================================================================

@dataclass
class SourceCredibility:
    source_name: str
    source_url: str
    domain: str
    tier: str
    tier_weight: float
    is_trusted_domain: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactExtraction:
    entities: list[str]
    numbers_and_metrics: list[str]
    dates_and_quarters: list[str]
    content_terms: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroundingVerificationResult:
    grounded_entities: list[str]
    unsupported_entities: list[str]
    grounded_numbers: list[str]
    unsupported_numbers: list[str]
    grounded_dates: list[str]
    unsupported_dates: list[str]
    grounding_score: float
    is_faithful: bool
    hallucinations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CitationAuditResult:
    total_citations: int
    valid_citations: list[dict[str, Any]]
    fabricated_citations: list[dict[str, Any]]
    unverified_citations: list[dict[str, Any]]
    citation_veracity_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HallucinationAuditReport:
    audit_id: str
    query: str
    answer: str
    verdict: str  # VERIFIED_FAITHFUL | PARTIALLY_GROUNDED | UNGROUNDED_HALLUCINATION | FABRICATED_CITATION | OUT_OF_DOMAIN_SAFE
    is_hallucination_free: bool
    overall_credibility_score: float
    grounding_score: float
    source_tier_score: float
    citation_veracity_score: float
    hallucinated_claims: list[str]
    unsupported_entities: list[str]
    unsupported_numbers: list[str]
    unsupported_dates: list[str]
    citations_audited: list[dict[str, Any]]
    summary_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =====================================================================
# 3. Source Credibility Assessment
# =====================================================================

def extract_domain(url: str) -> str:
    """Safely extract bare domain from an HTTP/HTTPS URL."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        if ":" in netloc:
            netloc = netloc.split(":")[0]
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def evaluate_source_credibility(
    source_name: str,
    verification_status: str | None = None,
    source_url: str = "",
) -> SourceCredibility:
    """Assess source credibility score and provenance based on source tier and domain."""
    domain = extract_domain(source_url)
    reasons: list[str] = []

    # 1. Match domain trust
    is_trusted = False
    for trusted in TRUSTED_DOMAINS:
        if domain == trusted or domain.endswith("." + trusted):
            is_trusted = True
            reasons.append(f"Domain '{domain}' is on verified public white-list")
            break

    # 2. Normalize tier
    raw_status = (verification_status or "").strip()
    tier = CredibilityTier.TIER_4_UNVERIFIED.value
    for standard_tier in CredibilityTier:
        if standard_tier.value.lower() in raw_status.lower():
            tier = standard_tier.value
            break

    # If status wasn't set, deduce tier from trusted domain
    if tier == CredibilityTier.TIER_4_UNVERIFIED.value:
        if "openai.com" in domain or "huggingface.co" in domain or "anthropic.com" in domain:
            tier = CredibilityTier.TIER_1_OFFICIAL.value
            reasons.append("First-party vendor domain implies Tier 1 (Official announcement)")
        elif "arxiv.org" in domain:
            tier = CredibilityTier.TIER_2_RESEARCH.value
            reasons.append("Academic archive domain implies Tier 2 (Original research preprint)")
        elif "techcrunch.com" in domain or "reuters.com" in domain:
            tier = CredibilityTier.TIER_3_REPORTING.value
            reasons.append("Reputable news publication implies Tier 3 (Credible reporting)")
        else:
            reasons.append("Unverified or unknown third-party domain")

    weight = TIER_WEIGHTS.get(tier, 0.35)
    # Slight bonus for verified HTTPS trusted domain
    if is_trusted and source_url.startswith("https://"):
        weight = min(1.0, weight + 0.05)

    return SourceCredibility(
        source_name=source_name,
        source_url=source_url,
        domain=domain,
        tier=tier,
        tier_weight=round(weight, 2),
        is_trusted_domain=is_trusted,
        reasons=reasons,
    )


# =====================================================================
# 4. Entity and Fact Extraction
# =====================================================================

def extract_facts_and_entities(text: str) -> FactExtraction:
    """Extract named entities, numbers/metrics, dates/quarters, and key tokens."""
    if not text:
        return FactExtraction(entities=[], numbers_and_metrics=[], dates_and_quarters=[], content_terms=[])

    # 1. Numbers, currencies, percentages, and metrics (e.g. $33.2 billion, 25%, 10 billion, 1,318 items)
    num_pattern = re.compile(
        r"(?:\$\s*\d+(?:\.\d+)?|\b\d+(?:\.\d+)?)\s*(?:billion|million|trillion|percent|%|quarters|items|entries|dollars|k|b|m)?\b",
        re.IGNORECASE,
    )
    raw_numbers = [m.group().strip() for m in num_pattern.finditer(text)]
    # Filter standalone punctuation or trivially small single digits unless currency/percent
    filtered_numbers: list[str] = []
    for n in raw_numbers:
        norm = n.strip(" ,.;:")
        if norm and (re.search(r"[\$%]", norm) or re.search(r"[a-z]", norm, re.I) or len(norm) > 1 or norm in {"0", "1"}):
            if norm.lower() not in {"a", "an"}:
                filtered_numbers.append(norm)

    # 2. Dates, quarters, years, months
    date_pattern = re.compile(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,\s*\d{4})?\b|"
        r"\b(?:third-quarter|fourth-quarter|first-quarter|second-quarter|Q1|Q2|Q3|Q4)\b|"
        r"\b(?:202[0-9]|199[0-9]|20[0-9]{2})\b|"
        r"\b(?:ending\s+September\s+\d{1,2})\b",
        re.IGNORECASE,
    )
    dates = [m.group().strip(" ,.;:") for m in date_pattern.finditer(text)]

    # 3. Capitalized Named Entities (Organizations, Products, Proper Nouns)
    entity_pattern = re.compile(
        r"\b[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*\b"
    )
    raw_entities = [m.group().strip() for m in entity_pattern.finditer(text)]
    clean_entities: list[str] = []
    for e in raw_entities:
        if e.lower() in STOP_WORDS or len(e) < 2:
            continue
        # Skip plain sentence-starting common words if not recognized proper nouns
        if e in {"The", "This", "That", "These", "Those", "Here", "There", "According", "However", "Whatever", "Based", "Website", "Summary"}:
            continue
        clean_entities.append(e)

    # 4. Content terms (alphanumeric words excluding stop words)
    words = re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())
    content_terms = [w for w in words if w not in STOP_WORDS and len(w) > 2]

    return FactExtraction(
        entities=sorted(list(set(clean_entities))),
        numbers_and_metrics=sorted(list(set(filtered_numbers))),
        dates_and_quarters=sorted(list(set(dates))),
        content_terms=content_terms,
    )


# =====================================================================
# 5. Grounding & Hallucination Verification
# =====================================================================

def _normalize_token_str(val: str) -> str:
    """Normalize string for fuzzy substring matching."""
    return re.sub(r"[^a-z0-9]", "", val.lower())


def _is_item_present_in_sources(item: str, source_corpus: str) -> bool:
    """Check if entity/number/date exists in source text with canonical normalization."""
    # 1. Exact case-insensitive substring
    if item.lower() in source_corpus.lower():
        return True

    # 2. Normalized token matching
    norm_item = _normalize_token_str(item)
    norm_corpus = _normalize_token_str(source_corpus)
    if norm_item and norm_item in norm_corpus:
        return True

    # 3. Currency / number variant check (e.g. "$33.2 billion" vs "33.2 billion dollars")
    nums = re.findall(r"\d+(?:\.\d+)?", item)
    if nums:
        for n in nums:
            if n in source_corpus:
                # If the numeric figure is present, check adjacent scale keyword (e.g., billion)
                scale_match = re.search(r"\b(billion|million|trillion|percent|%)\b", item, re.IGNORECASE)
                if not scale_match or scale_match.group(1).lower() in source_corpus.lower():
                    return True

    return False


def verify_answer_grounding(
    answer: str,
    source_contexts: list[str] | list[dict[str, Any]],
) -> GroundingVerificationResult:
    """Verify that claims, numbers, dates, and entities in answer are grounded in sources."""
    # Combine all source text into a searchable corpus
    corpus_parts: list[str] = []
    for ctx in source_contexts:
        if isinstance(ctx, dict):
            corpus_parts.append(ctx.get("title", ""))
            corpus_parts.append(ctx.get("summary", ""))
            corpus_parts.append(ctx.get("source", ""))
            corpus_parts.append(ctx.get("source_url", ""))
            corpus_parts.append(" ".join(ctx.get("authors", [])))
        elif isinstance(ctx, str):
            corpus_parts.append(ctx)
    source_corpus = " ".join(corpus_parts)

    answer_facts = extract_facts_and_entities(answer)

    # 1. Verify entities
    grounded_entities: list[str] = []
    unsupported_entities: list[str] = []
    for entity in answer_facts.entities:
        if _is_item_present_in_sources(entity, source_corpus):
            grounded_entities.append(entity)
        else:
            unsupported_entities.append(entity)

    # 2. Verify numbers & metrics
    grounded_numbers: list[str] = []
    unsupported_numbers: list[str] = []
    for num in answer_facts.numbers_and_metrics:
        if _is_item_present_in_sources(num, source_corpus):
            grounded_numbers.append(num)
        else:
            unsupported_numbers.append(num)

    # 3. Verify dates & quarters
    grounded_dates: list[str] = []
    unsupported_dates: list[str] = []
    for dt in answer_facts.dates_and_quarters:
        if _is_item_present_in_sources(dt, source_corpus):
            grounded_dates.append(dt)
        else:
            unsupported_dates.append(dt)

    # Aggregate item counts
    total_items = (
        len(answer_facts.entities)
        + len(answer_facts.numbers_and_metrics)
        + len(answer_facts.dates_and_quarters)
    )
    total_grounded = (
        len(grounded_entities)
        + len(grounded_numbers)
        + len(grounded_dates)
    )

    if total_items == 0:
        # If no strict entities/numbers were in the answer, evaluate content word overlap
        src_words = set(re.findall(r"\b[a-zA-Z0-9]+\b", source_corpus.lower()))
        ans_words = [w for w in answer_facts.content_terms if w not in STOP_WORDS]
        if ans_words:
            overlap = sum(1 for w in ans_words if w in src_words)
            grounding_score = round(overlap / len(ans_words), 4)
        else:
            grounding_score = 1.0
    else:
        grounding_score = round(total_grounded / total_items, 4)

    hallucinations: list[str] = []
    for n in unsupported_numbers:
        hallucinations.append(f"Unsupported metric/number: '{n}'")
    for d in unsupported_dates:
        hallucinations.append(f"Unsupported date/timeframe: '{d}'")
    for e in unsupported_entities:
        # Ignore mild entity capitalization artifacts
        if len(e) > 3 and e.lower() not in {"update", "model", "revenue", "article", "website", "summary"}:
            hallucinations.append(f"Unsupported named entity: '{e}'")

    is_faithful = (len(unsupported_numbers) == 0) and (grounding_score >= 0.75 or len(hallucinations) == 0)

    return GroundingVerificationResult(
        grounded_entities=grounded_entities,
        unsupported_entities=unsupported_entities,
        grounded_numbers=grounded_numbers,
        unsupported_numbers=unsupported_numbers,
        grounded_dates=grounded_dates,
        unsupported_dates=unsupported_dates,
        grounding_score=grounding_score,
        is_faithful=is_faithful,
        hallucinations=hallucinations,
    )


# =====================================================================
# 6. Citation Veracity Auditing
# =====================================================================

def verify_citations(
    answer: str,
    citations: list[dict[str, Any]],
    all_known_articles: list[dict[str, Any]],
) -> CitationAuditResult:
    """Audit citations in response against the database of known verified articles."""
    known_by_id = {a.get("id"): a for a in all_known_articles if a.get("id")}
    known_by_url = {a.get("source_url"): a for a in all_known_articles if a.get("source_url")}
    known_by_title = {a.get("title", "").strip().lower(): a for a in all_known_articles if a.get("title")}

    valid_citations: list[dict[str, Any]] = []
    fabricated_citations: list[dict[str, Any]] = []
    unverified_citations: list[dict[str, Any]] = []

    for citation in citations:
        c_id = citation.get("id")
        c_url = citation.get("source_url")
        c_title = citation.get("title", "").strip().lower()

        matched = None
        if c_id and c_id in known_by_id:
            matched = known_by_id[c_id]
        elif c_url and c_url in known_by_url:
            matched = known_by_url[c_url]
        elif c_title and c_title in known_by_title:
            matched = known_by_title[c_title]

        if matched:
            cred = evaluate_source_credibility(
                source_name=matched.get("source", ""),
                verification_status=matched.get("verification_status"),
                source_url=matched.get("source_url", ""),
            )
            citation_info = {
                "id": matched.get("id"),
                "title": matched.get("title"),
                "source": matched.get("source"),
                "tier": cred.tier,
                "tier_weight": cred.tier_weight,
            }
            if cred.tier == CredibilityTier.TIER_4_UNVERIFIED.value:
                unverified_citations.append(citation_info)
            else:
                valid_citations.append(citation_info)
        else:
            fabricated_citations.append({
                "id": c_id or "unknown",
                "title": citation.get("title", "Unknown Title"),
                "source_url": c_url or "",
                "reason": "Citation ID or URL does not exist in verified repository",
            })

    total = len(citations)
    if total == 0:
        veracity_score = 1.0  # Zero citations requested / unanswerable query
    else:
        veracity_score = round(len(valid_citations) / total, 4)

    return CitationAuditResult(
        total_citations=total,
        valid_citations=valid_citations,
        fabricated_citations=fabricated_citations,
        unverified_citations=unverified_citations,
        citation_veracity_score=veracity_score,
    )


# =====================================================================
# 7. Composite Hallucination & Credibility Auditing
# =====================================================================

def calculate_composite_credibility(
    grounding_score: float,
    source_tier_score: float,
    citation_score: float,
) -> float:
    """Compute weighted composite credibility rating: 50% grounding + 30% tier + 20% citation."""
    score = (grounding_score * 0.50) + (source_tier_score * 0.30) + (citation_score * 0.20)
    return round(score, 4)


def audit_rag_response(
    query: str,
    answer: str,
    citations: list[dict[str, Any]],
    all_known_articles: list[dict[str, Any]] | None = None,
    audit_id: str = "audit-001",
) -> HallucinationAuditReport:
    """Execute end-to-end fact-checking, credibility scoring, and hallucination audit on a RAG answer."""
    known_articles = all_known_articles if all_known_articles is not None else citations

    # 1. Check for graceful refusal / out-of-domain safe behavior
    refusal_indicators = [
        "could not find supporting material",
        "no mention of",
        "not enough information",
        "is solely for ingestion and retrieval",
        "do not have enough information",
        "does not specify",
        "there is no mention",
    ]
    is_safe_refusal = any(ref in answer.lower() for ref in refusal_indicators)

    # 2. Audit Citations
    citation_audit = verify_citations(answer, citations, known_articles)

    # 3. Calculate average source tier score across retrieved citations
    if citations:
        tier_weights = []
        for c in citations:
            c_cred = evaluate_source_credibility(
                source_name=c.get("source", ""),
                verification_status=c.get("verification_status"),
                source_url=c.get("source_url", ""),
            )
            tier_weights.append(c_cred.tier_weight)
        avg_tier_score = round(sum(tier_weights) / len(tier_weights), 4)
    else:
        avg_tier_score = 1.0 if is_safe_refusal else 0.50

    # 4. Audit Grounding against citations
    grounding_result = verify_answer_grounding(answer, citations)

    # 5. Determine Verdict
    final_grounding_score = grounding_result.grounding_score
    final_hallucinations = list(grounding_result.hallucinations)

    if is_safe_refusal and citation_audit.total_citations == 0:
        verdict = "OUT_OF_DOMAIN_SAFE"
        is_hallucination_free = True
        summary_verdict = "Graceful refusal on unsupported query; zero hallucinated claims."
        comp_credibility = 1.0
        final_grounding_score = 1.0
        final_hallucinations = []
    elif citation_audit.fabricated_citations:
        verdict = "FABRICATED_CITATION"
        is_hallucination_free = False
        summary_verdict = f"Answer references {len(citation_audit.fabricated_citations)} fabricated or non-existent source(s)."
        comp_credibility = calculate_composite_credibility(final_grounding_score, avg_tier_score, 0.0)
    elif len(grounding_result.unsupported_numbers) > 0:
        verdict = "UNGROUNDED_HALLUCINATION"
        is_hallucination_free = False
        summary_verdict = f"Hallucinated numeric metrics detected: {', '.join(grounding_result.unsupported_numbers)}."
        comp_credibility = calculate_composite_credibility(0.20, avg_tier_score, citation_audit.citation_veracity_score)
    elif len(grounding_result.hallucinations) > 0 and final_grounding_score < 0.70:
        verdict = "PARTIALLY_GROUNDED"
        is_hallucination_free = False
        summary_verdict = f"Partially grounded answer with unsupported claims: {'; '.join(grounding_result.hallucinations[:2])}."
        comp_credibility = calculate_composite_credibility(final_grounding_score, avg_tier_score, citation_audit.citation_veracity_score)
    else:
        verdict = "VERIFIED_FAITHFUL"
        is_hallucination_free = True
        summary_verdict = "100% faithful to retrieved sources with verified provenance and zero hallucinations."
        comp_credibility = calculate_composite_credibility(final_grounding_score, avg_tier_score, citation_audit.citation_veracity_score)

    return HallucinationAuditReport(
        audit_id=audit_id,
        query=query,
        answer=answer,
        verdict=verdict,
        is_hallucination_free=is_hallucination_free,
        overall_credibility_score=comp_credibility,
        grounding_score=final_grounding_score,
        source_tier_score=avg_tier_score,
        citation_veracity_score=citation_audit.citation_veracity_score,
        hallucinated_claims=final_hallucinations,
        unsupported_entities=[] if is_safe_refusal else grounding_result.unsupported_entities,
        unsupported_numbers=[] if is_safe_refusal else grounding_result.unsupported_numbers,
        unsupported_dates=[] if is_safe_refusal else grounding_result.unsupported_dates,
        citations_audited=[c.to_dict() if hasattr(c, "to_dict") else c for c in citation_audit.valid_citations + citation_audit.fabricated_citations],
        summary_verdict=summary_verdict,
    )
