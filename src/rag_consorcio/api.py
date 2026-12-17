"""HTTP API and the web page.

GET /             the page (static/index.html)
POST /ask         the answer, its citations and the passages used, in one response
POST /ask/stream  the same as server-sent events, so the page can show the answer
                  while the model writes it
POST /search      the passages only
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import retrieve, store
from .answer import Answer, answer
from .config import settings

log = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="RAG de consórcio", version="0.2.0")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: retrieve.Mode = "hybrid+rerank"


def _model() -> str:
    return settings.ollama_model if settings.llm_provider == "ollama" else settings.claude_model


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(PAGE, media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict:
    with store.connect() as conn:
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"status": "ok", "chunks": count, "provider": settings.llm_provider, "model": _model()}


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


def passage_view(i: int, c: dict) -> dict:
    return {
        "n": i,
        "id": c["id"],
        "title": f"{c['source_title']}, art. {c['article']}",
        "url": c["url"],
        "content": c["content"],
        "vector_rank": c.get("vector_rank"),
        "keyword_rank": c.get("keyword_rank"),
        "rerank_score": c.get("rerank_score"),
    }


def answer_view(result: Answer, passages: list[dict]) -> dict:
    """The answer with each citation tied to the number of the passage it came from."""
    by_title = {p["title"]: p["n"] for p in passages}
    return {
        "text": result.text,
        "model": result.model,
        "stop_reason": result.stop_reason,
        "usage": result.usage,
        "citations": [{**asdict(c), "n": by_title.get(c.title)} for c in result.citations],
    }


def _event(name: str, data) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def ask_events(q: Question, search=retrieve.search, connect=store.connect, stream=None, answer_fn=answer) -> Iterator[str]:
    """Server-sent events: status, passages, token (repeated), then done, or error."""
    started = time.monotonic()
    try:
        yield _event("status", {"step": "search"})
        with connect() as conn:
            chunks = search(conn, q.question, mode=q.mode)
        passages = [passage_view(i, c) for i, c in enumerate(chunks, start=1)]
        yield _event("passages", {"passages": passages, "seconds": round(time.monotonic() - started, 1)})

        yield _event("status", {"step": "answer", "model": _model()})
        if stream is None and settings.llm_provider == "ollama":
            from .answer_local import stream_local as stream
        if stream is not None:
            result = None
            for piece in stream(q.question, chunks):
                if isinstance(piece, Answer):
                    result = piece
                else:
                    yield _event("token", {"text": piece})
        else:
            # The Claude path returns the whole answer at once.
            result = answer_fn(q.question, chunks)
        yield _event("done", {**answer_view(result, passages), "seconds": round(time.monotonic() - started, 1)})
    except Exception as e:  # noqa: BLE001 - the page shows the error instead of hanging
        log.exception("ask failed")
        yield _event("error", {"message": f"{type(e).__name__}: {e}"})


@app.post("/ask/stream")
def ask_stream(q: Question) -> StreamingResponse:
    return StreamingResponse(
        ask_events(q), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
