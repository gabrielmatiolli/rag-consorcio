from types import SimpleNamespace as NS

from rag_consorcio.answer import answer

CHUNK = {
    "id": "res-bcb-285:art-23", "source_id": "res-bcb-285", "source_title": "Resolução BCB nº 285/2023",
    "url": "https://bcb.example/285", "article": "23", "part": 1, "heading": "",
    "content": "Art. 23. É vedada a cobrança de tarifa pela emissão de boletos.",
}


class FakeClient:
    def __init__(self, response):
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


def test_sends_search_results_and_reads_citations():
    citation = NS(type="search_result_location", title="Resolução BCB nº 285/2023, art. 23",
                  source="https://bcb.example/285#art23", cited_text="É vedada a cobrança de tarifa")
    response = NS(
        stop_reason="end_turn", model="claude-opus-5-5", usage=NS(input_tokens=10, output_tokens=5),
        content=[NS(type="thinking", thinking=""),
                 NS(type="text", text="Não pode.", citations=[citation, citation])],
    )
    client = FakeClient(response)
    result = answer("Pode cobrar boleto?", [CHUNK], client=client)

    sent = client.calls[0]["messages"][0]["content"]
    assert sent[0]["type"] == "search_result" and sent[0]["citations"] == {"enabled": True}
    assert sent[-1] == {"type": "text", "text": "Pode cobrar boleto?"}
    assert client.calls[0]["fallbacks"] == "default"
    assert result.text == "Não pode."
    assert len(result.citations) == 1  # duplicates collapsed
    assert result.citations[0].title.endswith("art. 23")


def test_refusal_returns_no_content():
    response = NS(stop_reason="refusal", model="m", usage=NS(input_tokens=1, output_tokens=0), content=[])
    result = answer("?", [CHUNK], client=FakeClient(response))
    assert result.stop_reason == "refusal" and not result.citations
