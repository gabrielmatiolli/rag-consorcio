"""Postgres + pgvector: one table holds the text, its vector and its tsvector."""

from __future__ import annotations

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import settings
from .parse import Chunk


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def reset(conn: psycopg.Connection, dim: int) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            id           text PRIMARY KEY,
            source_id    text NOT NULL,
            source_title text NOT NULL,
            url          text NOT NULL,
            article      text NOT NULL,
            part         int  NOT NULL,
            heading      text NOT NULL,
            content      text NOT NULL,
            embedding    vector({dim}) NOT NULL,
            tsv          tsvector GENERATED ALWAYS AS (to_tsvector('portuguese', content)) STORED
        )
        """
    )
    conn.execute("CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops)")
    conn.execute("CREATE INDEX ON chunks USING gin (tsv)")


def insert(conn: psycopg.Connection, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (id, source_id, source_title, url, article, part, heading, content, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (c.id, c.source_id, c.source_title, c.url, c.article, c.part, c.heading,
                 c.content, np.array(v, dtype=np.float32))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )


COLUMNS = "id, source_id, source_title, url, article, part, heading, content"


def vector_search(conn: psycopg.Connection, vector: list[float], limit: int) -> list[dict]:
    rows = conn.execute(
        f"SELECT {COLUMNS} FROM chunks ORDER BY embedding <=> %s LIMIT %s",
        (np.array(vector, dtype=np.float32), limit),
    ).fetchall()
    return [_row(r) for r in rows]


def keyword_search(conn: psycopg.Connection, query: str, limit: int) -> list[dict]:
    """Keyword search where each matching word counts by how rare it is.

    The first version OR-ed every word and ranked with ts_rank_cd, which counts
    occurrences: words like "consórcio" and "administradora" appear in most
    articles, so they decided the ranking. Here each stemmed query word gets an
    IDF weight, ln(N / documents containing it), words found in more than
    ``KEYWORD_MAX_DF`` of the chunks are dropped, and a chunk scores the sum of
    the weights of the query words it contains.
    """
    rows = conn.execute(
        f"""
        WITH total AS (SELECT count(*)::float AS n FROM chunks),
        stats AS (SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')),
        terms AS (
            SELECT DISTINCT t.lexeme, ln(total.n / s.ndoc) AS idf
            FROM unnest(to_tsvector('portuguese', %s)) AS t
            JOIN stats s ON s.word = t.lexeme, total
        )
        SELECT {COLUMNS},
               sum(terms.idf) / CASE WHEN %s THEN ln(1 + length(chunks.tsv)) ELSE 1 END AS score
        FROM chunks
        CROSS JOIN LATERAL unnest(chunks.tsv) AS d
        JOIN terms ON terms.lexeme = d.lexeme
        GROUP BY chunks.id
        ORDER BY score DESC, chunks.id
        LIMIT %s
        """,
        (query, settings.keyword_length_norm, limit),
    ).fetchall()
    return [_row(r[:-1]) for r in rows]


def _row(r) -> dict:
    keys = [k.strip() for k in COLUMNS.split(",")]
    return dict(zip(keys, r, strict=True))
