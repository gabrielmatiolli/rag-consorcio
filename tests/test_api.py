import json
from contextlib import contextmanager

from fastapi.testclient import TestClient

from rag_consorcio import api, embed, retrieve, store
from rag_consorcio.answer import Answer
from rag_consorcio.answer_local import stream_local


def chunk(article: str, text: str) -> dict:
    return {"id": f"res-bcb-285:art-{article}", "source_id": "res-bcb-285",
            "source_title": "Resolução BCB nº 285/2023", "url": "https://bcb.example/285",
            "article": article, "part": 1, "heading": "", "content": text}


CHUNKS = [chunk("23", "É vedada a cobrança de tarifa pela emissão de boletos."),
          chunk("24", "As despesas com auditoria são da administradora.")]


@contextmanager
def no_db():
    yield None


def parse(events: list[str]) -> list[tuple[str, dict]]:
    out = []
    for e in events:
        name, data = e.strip().split("\n")
        out.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def fake_ollama(pieces: list[str]):
    def chat_stream(messages):
        for p in pieces:
            yield {"message": {"content": p}, "done": False}
        yield {"message": {"content": ""}, "done": True, "model": "qwen2.5:7b",
               "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 7}
    return chat_stream


def test_stream_local_yields_pieces_then_the_parsed_answer():
    out = list(stream_local("Pode cobrar boleto?", CHUNKS, chat_stream=fake_ollama(["Não pode", " cobrar [1].", " Veja [9]."])))
    assert out[:3] == ["Não pode", " cobrar [1].", " Veja [9]."]
    result = out[-1]
    assert isinstance(result, Answer)
    assert result.text == "Não pode cobrar [1]. Veja [9]."
    assert [c.title for c in result.citations] == ["Resolução BCB nº 285/2023, art. 23"]
    assert result.usage == {"input_tokens": 100, "output_tokens": 7, "invalid_citations": 1}


def test_ask_events_stream_passages_tokens_and_citations_tied_to_passage_numbers():
    q = api.Question(question="Pode cobrar boleto?")
    stream = lambda question, chunks: stream_local(question, chunks, chat_stream=fake_ollama(["Não [2]", " pode [1]."]))  # noqa: E731
    events = parse(list(api.ask_events(q, search=lambda conn, query, mode: CHUNKS, connect=no_db, stream=stream)))

    names = [n for n, _ in events]
    assert names == ["status", "passages", "status", "token", "token", "done"]
    passages = events[1][1]["passages"]
    assert [(p["n"], p["title"]) for p in passages] == [(1, "Resolução BCB nº 285/2023, art. 23"), (2, "Resolução BCB nº 285/2023, art. 24")]
    done = events[-1][1]
    assert done["text"] == "Não [2] pode [1]."
    assert [c["n"] for c in done["citations"]] == [2, 1]


def test_ask_events_without_streaming_backend_sends_the_whole_answer():
    q = api.Question(question="Pode cobrar boleto?")
    fixed = Answer(text="Não pode.", model="claude-opus-5-5")
    events = parse(list(api.ask_events(q, search=lambda conn, query, mode: CHUNKS, connect=no_db,
                                       answer_fn=lambda question, chunks: fixed)))
    assert [n for n, _ in events][-1] == "done" and "token" not in [n for n, _ in events]


def test_ask_events_reports_errors_instead_of_hanging():
    def broken(conn, query, mode):
        raise ConnectionError("banco fora do ar")

    events = parse(list(api.ask_events(api.Question(question="Pode?"), search=broken, connect=no_db)))
    assert events[-1] == ("error", {"message": "ConnectionError: banco fora do ar"})


def test_page_is_served():
    res = TestClient(api.app).get("/")
    assert res.status_code == 200 and "/ask/stream" in res.text


def test_hybrid_search_records_which_search_found_each_passage(monkeypatch):
    a, b, c = (chunk(n, f"texto {n}") for n in ("1", "2", "3"))
    monkeypatch.setattr(embed, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(store, "vector_search", lambda conn, v, n: [dict(a), dict(b)])
    monkeypatch.setattr(store, "keyword_search", lambda conn, q, n: [dict(c), dict(a)])
    monkeypatch.setattr(embed, "rerank", lambda q, texts: [0.5, 0.1, 0.9][: len(texts)])

    rows = {r["id"]: r for r in retrieve.search(None, "q", mode="hybrid+rerank", top_k=3)}
    assert (rows[a["id"]]["vector_rank"], rows[a["id"]]["keyword_rank"]) == (1, 2)
    assert (rows[b["id"]].get("vector_rank"), rows[b["id"]].get("keyword_rank")) == (2, None)
    assert (rows[c["id"]].get("vector_rank"), rows[c["id"]].get("keyword_rank")) == (None, 1)
    assert all(isinstance(r["rerank_score"], float) for r in rows.values())
