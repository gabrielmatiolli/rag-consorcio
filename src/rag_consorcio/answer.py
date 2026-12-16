"""Answers a question with Claude, citing the retrieved articles.

The retrieved chunks go in as ``search_result`` blocks with citations on, so
every sentence Claude writes from them comes back tied to the exact passage it
used. The API checks the cited text against what was sent, so a citation can't
point at an article that was never retrieved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from .config import settings

SYSTEM = """Você responde perguntas sobre as regras de consórcio no Brasil usando \
somente os trechos da Lei nº 11.795/2008 e da Resolução BCB nº 285/2023 enviados \
na mensagem.

- Baseie cada afirmação em um trecho e cite-o.
- Se os trechos não bastam para responder, diga isso com clareza e diga o que \
falta, em vez de completar com conhecimento próprio.
- Escreva em português, em linguagem simples, para quem não é da área jurídica. \
Cite o número do artigo quando ajudar a pessoa a conferir.
- Isto é informação sobre a norma, não orientação jurídica para um caso concreto. \
Quando a pergunta for sobre um caso pessoal, diga isso em uma frase."""


@dataclass
class Citation:
    title: str
    source: str
    cited_text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None
    usage: dict = field(default_factory=dict)


def _search_result(chunk: dict) -> dict:
    return {
        "type": "search_result",
        "source": f"{chunk['url']}#art{chunk['article']}",
        "title": f"{chunk['source_title']}, art. {chunk['article']}",
        "content": [{"type": "text", "text": chunk["content"]}],
        "citations": {"enabled": True},
    }


def answer(question: str, chunks: list[dict], client: anthropic.Anthropic | None = None) -> Answer:
    """Answers with the backend set in LLM_PROVIDER: "claude" (default) or "ollama"."""
    if settings.llm_provider == "ollama" and client is None:
        from .answer_local import answer_local

        return answer_local(question, chunks)
    return answer_claude(question, chunks, client)


def answer_claude(question: str, chunks: list[dict], client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=settings.claude_model,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": settings.effort},
        # If a safety classifier declines, the API retries on a fallback model
        # inside the same call instead of returning an empty answer.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": [*(_search_result(c) for c in chunks), {"type": "text", "text": question}],
            }
        ],
    )

    if response.stop_reason == "refusal":
        return Answer(
            text="Não foi possível responder a esta pergunta.",
            stop_reason=response.stop_reason,
            model=response.model,
        )

    parts: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for c in getattr(block, "citations", None) or []:
            key = (getattr(c, "source", ""), getattr(c, "cited_text", ""))
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                Citation(
                    title=getattr(c, "title", "") or "",
                    source=key[0] or "",
                    cited_text=key[1] or "",
                )
            )

    return Answer(
        text="".join(parts).strip(),
        citations=citations,
        stop_reason=response.stop_reason,
        model=response.model,
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    )
