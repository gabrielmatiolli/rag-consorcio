import json

import pytest

from rag_consorcio.parse import html_to_lines, lines_to_chunks, parse_source
from rag_consorcio.sources import SOURCES, SOURCES_BY_ID, Source

FAKE = Source(id="fake", title="Lei Teste", url="u", download_url="u", file="x", kind="planalto-html",
              stop_patterns=(r"^Brasília,",))


def chunks_from(html: str, **kw):
    return lines_to_chunks(html_to_lines(html), FAKE, **kw)


def test_one_chunk_per_article_with_paragraphs_attached():
    html = """<p>CAPÍTULO I DO SISTEMA</p><p>Art. 1 o Primeira regra.</p>
              <p>§ 1 o Detalhe da regra.</p><p>Art. 2º Segunda regra.</p>"""
    chunks = chunks_from(html)
    assert [c.id for c in chunks] == ["fake:art-1", "fake:art-2"]
    assert "§ 1 o Detalhe da regra." in chunks[0].content
    assert chunks[0].heading == "CAPÍTULO I DO SISTEMA"


def test_struck_text_vetoed_and_revoked_articles_are_dropped():
    html = """<p>Art. 1 o Vale. <strike>Texto antigo.</strike></p>
              <p>Art. 2 o (VETADO )</p>
              <p>Art. 3 o Regra antiga. (Revogado pela Lei nº 13.506, de 2017)</p>
              <p>Art. 4 o Também vale.</p><p>Brasília, 8 de outubro de 2008.</p><p>Art. 5 o fora</p>"""
    chunks = chunks_from(html)
    assert [c.article for c in chunks] == ["1", "4"]
    assert "Texto antigo" not in chunks[0].content


def test_lettered_articles_and_chapter_title_on_next_line():
    html = "<p>CAPÍTULO III</p><p>DA CONSTITUIÇÃO</p><p>Art. 25-A. Regra nova.</p>"
    (chunk,) = chunks_from(html)
    assert chunk.id == "fake:art-25-A"
    assert chunk.heading == "CAPÍTULO III DA CONSTITUIÇÃO"


def test_long_article_is_split_and_keeps_its_label():
    html = "<p>Art. 7 o Caput.</p>" + "".join(f"<p>{'x' * 90} {i}</p>" for i in range(30))
    chunks = chunks_from(html, max_chars=500)
    assert len(chunks) > 1
    assert all(c.article == "7" for c in chunks)
    assert chunks[1].id == "fake:art-7#2"
    assert chunks[1].content.startswith("(continuação do art. 7)")
    assert all(len(c.content) <= 600 for c in chunks)


@pytest.mark.parametrize("source", SOURCES, ids=lambda s: s.id)
def test_real_documents_parse(source):
    if not source.path.exists():
        pytest.skip("rode `rag download` primeiro")
    chunks = parse_source(source)
    articles = {c.article for c in chunks}
    assert "1" in articles
    assert len({c.id for c in chunks}) == len(chunks)


def test_eval_questions_point_to_real_articles():
    from pathlib import Path

    from rag_consorcio.parse import parse_source

    if not all(s.path.exists() for s in SOURCES):
        pytest.skip("rode `rag download` primeiro")
    known = {c.id.split("#")[0] for s in SOURCES for c in parse_source(s)}
    path = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        for expected in q["expected"]:
            assert expected in known, (q["id"], expected)
    assert SOURCES_BY_ID
