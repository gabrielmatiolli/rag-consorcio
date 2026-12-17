"""Hybrid retrieval: vector search and keyword search, fused, then reranked.

Vector search finds paraphrases ("desistir do consórcio" -> "exclusão do
consorciado"); keyword search finds exact legal terms and numbers ("art. 22",
"lance"). Reciprocal Rank Fusion combines the two lists without having to
calibrate their scores against each other.
"""

from __future__ import annotations

from typing import Literal

from . import embed, store
from .config import settings

Mode = Literal["vector", "keyword", "hybrid", "hybrid+rerank"]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: scores[d], reverse=True)


def search(conn, query: str, mode: Mode = "hybrid+rerank", top_k: int | None = None) -> list[dict]:
    top_k = top_k or settings.top_k
    n = settings.candidates

    if mode == "vector":
        return store.vector_search(conn, embed.embed_query(query), top_k)
    if mode == "keyword":
        return store.keyword_search(conn, query, top_k)

    by_vector = store.vector_search(conn, embed.embed_query(query), n)
    by_keyword = store.keyword_search(conn, query, n)
    rows = {r["id"]: r for r in by_vector + by_keyword}
    # Kept on each row so the interface can show which search found a passage.
    for name, ranking in (("vector_rank", by_vector), ("keyword_rank", by_keyword)):
        for rank, r in enumerate(ranking, start=1):
            rows[r["id"]][name] = rank
    fused = [rows[i] for i in rrf([[r["id"] for r in by_vector], [r["id"] for r in by_keyword]])]

    if mode == "hybrid":
        return fused[:top_k]

    pool = fused[:n]
    scores = embed.rerank(query, [f"{r['source_title']}, art. {r['article']}\n{r['content']}" for r in pool])
    ranked = sorted(zip(scores, pool, strict=True), key=lambda x: x[0], reverse=True)
    for score, r in ranked:
        r["rerank_score"] = float(score)
    return [r for _, r in ranked[:top_k]]
