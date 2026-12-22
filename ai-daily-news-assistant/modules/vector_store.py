"""Vector storage and semantic retrieval using ChromaDB and local Ollama embeddings."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EMBEDDING_MODEL = "embeddinggemma:latest"
EMBEDDING_DIM = 768


def _deterministic_hash_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Generate a deterministic normalized vector for text when offline."""
    tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    if not tokens:
        return [0.0] * dim

    vec = [0.0] * dim
    for token in tokens:
        # Word-level bucket
        h1 = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx1 = h1 % dim
        sign1 = 1.0 if (h1 >> 16) % 2 == 0 else -1.0
        vec[idx1] += sign1 * 1.5

        # Character tri-grams for subword similarity
        for i in range(max(len(token) - 2, 1)):
            trigram = token[i : i + 3]
            h2 = int(hashlib.sha256(trigram.encode("utf-8")).hexdigest(), 16)
            idx2 = h2 % dim
            sign2 = 1.0 if (h2 >> 16) % 2 == 0 else -1.0
            vec[idx2] += sign2 * 0.5

    # L2 normalize
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return [0.0] * dim
    return [round(x / norm, 6) for x in vec]


def get_embedding(
    text: str,
    model: str | None = None,
    use_ollama: bool = True,
) -> list[float]:
    """Generate float vector embedding via local Ollama or deterministic fallback."""
    cleaned = (text or "").strip()
    if not cleaned:
        return [0.0] * EMBEDDING_DIM

    if use_ollama:
        try:
            import ollama
            active_model = model or os.getenv("OLLAMA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
            res = ollama.embeddings(model=active_model, prompt=cleaned)
            vec = res.get("embedding", [])
            if vec and isinstance(vec, list) and len(vec) > 0:
                # Ensure float values
                return [float(x) for x in vec]
        except Exception:
            pass

    return _deterministic_hash_vector(cleaned, dim=EMBEDDING_DIM)


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two float vectors."""
    if len(vec1) != len(vec2) or not vec1 or not vec2:
        return 0.0
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return max(min(dot / (norm1 * norm2), 1.0), -1.0)


class ChromaArticleStore:
    """Persistent or in-memory vector storage for articles using ChromaDB."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "news_articles",
        in_memory: bool = False,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        use_ollama: bool = True,
    ) -> None:
        import chromadb

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.use_ollama = use_ollama

        if in_memory or persist_dir is None:
            self.client = chromadb.EphemeralClient()
            self.persist_dir = None
        else:
            self.persist_dir = Path(persist_dir)
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        # Cosine distance collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return number of documents in collection."""
        return self.collection.count()

    def clear(self) -> None:
        """Delete all records from collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_articles(
        self,
        articles: list[dict[str, Any]],
        batch_size: int = 50,
    ) -> int:
        """Index or upsert a list of article records into the ChromaDB collection."""
        if not articles:
            return 0

        indexed_count = 0
        for i in range(0, len(articles), batch_size):
            batch = articles[i : i + batch_size]
            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []
            embeddings: list[list[float]] = []

            for art in batch:
                aid = str(art.get("id", "")).strip()
                if not aid:
                    continue

                title = str(art.get("title", "")).strip()
                summary = str(art.get("summary", "")).strip()
                category = str(art.get("category", "")).strip()
                source = str(art.get("source", "")).strip()
                url = str(art.get("url") or art.get("source_url") or "").strip()
                published_at = str(art.get("published_at", "")).strip()
                status = str(art.get("verification_status", "Unverified")).strip()

                doc_text = f"{title}. {summary}" if summary else title
                emb = get_embedding(doc_text, model=self.embedding_model, use_ollama=self.use_ollama)

                ids.append(aid)
                documents.append(doc_text)
                embeddings.append(emb)
                metadatas.append({
                    "title": title,
                    "source": source,
                    "url": url,
                    "published_at": published_at,
                    "category": category,
                    "verification_status": status,
                })

            if ids:
                self.collection.upsert(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                indexed_count += len(ids)

        return indexed_count

    def search(
        self,
        query: str,
        limit: int = 4,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Perform semantic vector retrieval for a query."""
        if not query or self.count() == 0:
            return []

        query_emb = get_embedding(query, model=self.embedding_model, use_ollama=self.use_ollama)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_emb],
            "n_results": min(limit, self.count()),
            "include": ["metadatas", "documents", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self.collection.query(**kwargs)

        results: list[dict[str, Any]] = []
        if not res or not res.get("ids") or not res["ids"][0]:
            return results

        matched_ids = res["ids"][0]
        matched_metas = res["metadatas"][0] if res.get("metadatas") else [{}] * len(matched_ids)
        matched_docs = res["documents"][0] if res.get("documents") else [""] * len(matched_ids)
        distances = res["distances"][0] if res.get("distances") else [0.0] * len(matched_ids)

        for mid, meta, doc, dist in zip(matched_ids, matched_metas, matched_docs, distances):
            # Chroma cosine distance: 0 (identical) to 2 (opposite)
            similarity = max(round(1.0 - (dist / 2.0), 4), 0.0)
            item = dict(meta)
            item["id"] = mid
            item["document"] = doc
            item["distance"] = round(dist, 4)
            item["similarity_score"] = similarity
            results.append(item)

        return results


def hybrid_search(
    query: str,
    articles: list[dict[str, Any]],
    vector_store: ChromaArticleStore | None = None,
    limit: int = 4,
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """Hybrid retrieval combining dense vector similarity with sparse lexical matching."""
    from modules.rag_pipeline import _terms

    query_terms = _terms(query)
    articles_by_id = {a["id"]: a for a in articles}

    # 1. Lexical scores
    lexical_scores: dict[str, float] = {}
    for aid, article in articles_by_id.items():
        searchable = " ".join([
            article.get("title", ""),
            article.get("summary", ""),
            article.get("category", ""),
            article.get("source", ""),
        ])
        overlap = len(query_terms & _terms(searchable))
        if overlap > 0:
            lexical_scores[aid] = overlap / max(len(query_terms), 1)
        else:
            lexical_scores[aid] = 0.0

    # 2. Vector scores
    vector_scores: dict[str, float] = {}
    if vector_store and vector_store.count() > 0:
        vec_matches = vector_store.search(query, limit=max(limit * 3, 10))
        for m in vec_matches:
            vector_scores[m["id"]] = m.get("similarity_score", 0.0)

    # 3. Combine scores
    combined: list[tuple[float, dict[str, Any]]] = []
    for aid, article in articles_by_id.items():
        v_score = vector_scores.get(aid, 0.0)
        l_score = lexical_scores.get(aid, 0.0)
        final_score = (alpha * v_score) + ((1.0 - alpha) * l_score)
        if final_score > 0:
            item = dict(article)
            item["hybrid_score"] = round(final_score, 4)
            item["vector_similarity"] = round(v_score, 4)
            item["lexical_overlap"] = round(l_score, 4)
            combined.append((final_score, item))

    combined.sort(
        key=lambda pair: (pair[0], pair[1].get("published_at", "")),
        reverse=True,
    )
    return [item for _, item in combined[:limit]]
