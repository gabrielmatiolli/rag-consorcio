"""The public documents the assistant answers from."""

from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    url: str
    download_url: str
    file: str
    kind: str  # "planalto-html" or "bcb-json"
    encoding: str = "utf-8"
    # A line matching any of these ends the normative text (signatures, notes).
    stop_patterns: tuple[str, ...] = field(default_factory=tuple)

    @property
    def path(self) -> Path:
        return RAW_DIR / self.file


SOURCES: tuple[Source, ...] = (
    Source(
        id="lei-11795",
        title="Lei nº 11.795/2008",
        url="https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/lei/l11795.htm",
        download_url="https://www.planalto.gov.br/ccivil_03/_ato2007-2010/2008/lei/l11795.htm",
        file="lei-11795-2008.htm",
        kind="planalto-html",
        encoding="cp1252",
        stop_patterns=(r"^Brasília,",),
    ),
    Source(
        id="res-bcb-285",
        title="Resolução BCB nº 285/2023",
        url="https://www.bcb.gov.br/estabilidadefinanceira/exibenormativo?tipo=Resolu%C3%A7%C3%A3o%20BCB&numero=285",
        download_url="https://www.bcb.gov.br/api/conteudo/app/normativos/exibenormativo?p1=Resolu%C3%A7%C3%A3o%20BCB&p2=285",
        file="resolucao-bcb-285-2023.json",
        kind="bcb-json",
        stop_patterns=(r"Diretor de Regulação$",),
    ),
)

SOURCES_BY_ID = {s.id: s for s in SOURCES}
