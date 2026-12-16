"""Local embeddings and reranking, so retrieval costs nothing per query.

The E5 family expects "query: " and "passage: " prefixes; leaving them out
measurably hurts retrieval, so they are added here and nowhere else.
"""

from functools import lru_cache

from .config import settings


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model)


def dimension() -> int:
    m = _model()
    return (getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension)()


def embed_passages(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        [f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=16
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return _model().encode(f"query: {text}", normalize_embeddings=True).tolist()


def rerank(query: str, texts: list[str]) -> list[float]:
    pairs = [(query, t) for t in texts]
    return _reranker().predict(pairs, batch_size=settings.rerank_batch_size).tolist()
