"""Answers with a local model through Ollama: free, offline, and weaker.

Local models have no citations API, so the passages are numbered and the model
is asked to cite them as [1], [2]. The numbers are checked against the passages
that were actually sent: a number outside the list is dropped and counted, so
the evaluation sees invented citations instead of hiding them.
"""

from __future__ import annotations

import json
import re
import urllib.request

from .answer import Answer, Citation
from .config import settings

# A 3B model latched onto a quoted "not covered" sentence and used it for every
# question. Asking the question before and after the passages, and asking it to
# name the relevant passage first, fixed that on the sample questions.
SYSTEM = """Você explica regras de consórcio no Brasil para leigos, em português, \
usando apenas os trechos numerados da Lei nº 11.795/2008 e da Resolução BCB nº 285/2023 \
enviados na mensagem. Cite o número do trecho entre colchetes depois de cada \
afirmação, por exemplo [2]. Não use conhecimento próprio."""

CITE_RE = re.compile(r"\[(\d+)\]")


def _prompt(question: str, chunks: list[dict]) -> str:
    passages = "\n\n".join(
        f"[{i}] {c['source_title']}, art. {c['article']}\n{c['content']}"
        for i, c in enumerate(chunks, start=1)
    )
    return (
        f"Pergunta: {question}\n\nTrechos:\n\n{passages}\n\n"
        f"Pergunta (repetida): {question}\n"
        "Primeiro diga qual trecho trata do assunto, depois responda em até 3 frases "
        "com a citação. Se nenhum trecho trata do assunto, diga que os trechos não respondem."
    )


def _chat(messages: list[dict]) -> dict:
    body = json.dumps({
        "model": settings.ollama_model,
        "messages": messages,
        "stream": False,
        # Low temperature: the task is to restate the passages, not to be creative.
        "options": {"temperature": 0.1, "num_ctx": 8192},
    }).encode()
    req = urllib.request.Request(
        f"{settings.ollama_url}/api/chat", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def answer_local(question: str, chunks: list[dict], chat=_chat) -> Answer:
    data = chat([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _prompt(question, chunks)},
    ])
    text = data["message"]["content"].strip()

    citations, invalid, seen = [], 0, set()
    for n in (int(m) for m in CITE_RE.findall(text)):
        if not 1 <= n <= len(chunks):
            invalid += 1
            continue
        if n in seen:
            continue
        seen.add(n)
        c = chunks[n - 1]
        citations.append(Citation(
            title=f"{c['source_title']}, art. {c['article']}",
            source=f"{c['url']}#art{c['article']}",
            cited_text=c["content"][:200],
        ))

    return Answer(
        text=text,
        citations=citations,
        stop_reason=data.get("done_reason"),
        model=data.get("model", settings.ollama_model),
        usage={
            "input_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0),
            "invalid_citations": invalid,
        },
    )
