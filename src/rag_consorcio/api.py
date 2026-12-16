"""HTTP API: POST /ask returns the answer, its citations and the passages used."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import retrieve, store
from .answer import answer

app = FastAPI(title="RAG de consórcio", version="0.1.0")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: retrieve.Mode = "hybrid+rerank"


@app.get("/health")
def health() -> dict:
    with store.connect() as conn:
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"status": "ok", "chunks": count}


@app.post("/search")
def search(q: Question) -> list[dict]:
    with store.connect() as conn:
        return retrieve.search(conn, q.question, mode=q.mode)


@app.post("/ask")
def ask(q: Question) -> dict:
    with store.connect() as conn:
        chunks = retrieve.search(conn, q.question, mode=q.mode)
    result = answer(q.question, chunks)
    return {**asdict(result), "passages": [c["id"] for c in chunks]}
