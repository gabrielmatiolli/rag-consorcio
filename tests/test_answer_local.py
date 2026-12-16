from rag_consorcio.answer_local import answer_local

NOT_COVERED = "Os trechos não respondem."


def chunk(article: str, text: str) -> dict:
    return {"id": f"res-bcb-285:art-{article}", "source_id": "res-bcb-285",
            "source_title": "Resolução BCB nº 285/2023", "url": "https://bcb.example/285",
            "article": article, "part": 1, "heading": "", "content": text}


CHUNKS = [chunk("23", "É vedada a cobrança de tarifa pela emissão de boletos."),
          chunk("24", "As despesas com auditoria são da administradora.")]


def fake_chat(reply: str):
    sent = []

    def chat(messages):
        sent.append(messages)
        return {"message": {"content": reply}, "model": "qwen2.5:3b", "done_reason": "stop",
                "prompt_eval_count": 100, "eval_count": 20}

    return chat, sent


def test_numbered_citations_map_to_passages_and_invalid_ones_are_counted():
    chat, sent = fake_chat("Não pode cobrar pelo boleto [1]. A auditoria é paga pela administradora [2][1]. Veja [7].")
    result = answer_local("Pode cobrar boleto?", CHUNKS, chat=chat)

    prompt = sent[0][1]["content"]
    assert "[1] Resolução BCB nº 285/2023, art. 23" in prompt and "[2]" in prompt
    assert [c.title.rsplit(" ", 1)[-1] for c in result.citations] == ["23", "24"]
    assert result.usage["invalid_citations"] == 1


def test_not_covered_answer_has_no_citations():
    chat, _ = fake_chat(NOT_COVERED)
    result = answer_local("Qual a taxa da Caixa?", CHUNKS, chat=chat)
    assert result.citations == [] and result.text == NOT_COVERED
