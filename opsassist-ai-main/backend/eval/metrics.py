"""Deterministic retrieval metrics and lightweight lexical reranker."""
import re
from typing import Iterable


def _normalize_sources(sources: Iterable[str]) -> list[str]:
    return [str(s).strip().lower() for s in sources if s]


def precision_at_k(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Fraction of top-k retrieved items whose source is in relevant_sources."""
    if k <= 0:
        return 0.0
    rel = set(_normalize_sources(relevant_sources))
    if not rel:
        return 0.0
    top = _normalize_sources(retrieved_sources[:k])
    if not top:
        return 0.0
    hits = sum(1 for src in top if src in rel)
    return round(hits / len(top), 4)


def recall_at_k(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Fraction of unique relevant_sources retrieved within top-k."""
    rel = set(_normalize_sources(relevant_sources))
    if not rel:
        return 0.0
    top = set(_normalize_sources(retrieved_sources[:k]))
    hits = len(rel & top)
    return round(hits / len(rel), 4)


def mrr(retrieved_sources: list[str], relevant_sources: list[str]) -> float:
    """Reciprocal rank of the first retrieved item matching relevant_sources."""
    rel = set(_normalize_sources(relevant_sources))
    if not rel:
        return 0.0
    for idx, src in enumerate(_normalize_sources(retrieved_sources), start=1):
        if src in rel:
            return round(1.0 / idx, 4)
    return 0.0


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def rerank_lexical(query: str, docs: list[dict], top_k: int, alpha: float = 0.7) -> list[dict]:
    """
    Lightweight deterministic reranker combining normalized vector score (alpha)
    with query-document token overlap (1 - alpha).
    """
    q_tokens = _tokenize(query)
    scored = []
    for doc in docs:
        vec_score = float(doc.get("score_pct", 0.0)) / 100.0
        d_tokens = _tokenize(doc.get("content", ""))
        overlap = (len(q_tokens & d_tokens) / len(q_tokens)) if q_tokens else 0.0
        combined = alpha * vec_score + (1.0 - alpha) * overlap
        item = dict(doc)
        item["rerank_score"] = round(combined, 4)
        scored.append(item)

    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    return scored[:top_k]
