"""Turns the official HTML into one chunk per article.

Legal text has a natural unit: the article. Splitting by article keeps every
paragraph and item next to the rule it belongs to, and gives each chunk an id
that a person can check ("Lei 11.795, art. 22"). Articles longer than
``max_chars`` are split at line boundaries and keep the article label.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from bs4 import BeautifulSoup

from .sources import Source

ARTICLE_RE = re.compile(
    r"^Art\.\s*(?P<num>\d+)(?:\s*[-–]\s*(?P<letter>[A-Z]))?\s*(?:º|°|o\b)?\.?\s*"
)
HEADING_RE = re.compile(r"^(CAPÍTULO|Capítulo|SEÇÃO|Seção|Subseção|SUBSEÇÃO)\b")
# A caput that is only "(VETADO)" or "(Revogado ...)", or that ends in a
# revocation note (Planalto does not always strike the revoked wording).
EMPTY_CAPUT_RE = re.compile(r"^\(\s*(VETADO|Revogad[oa][^)]*)\s*\)\.?$", re.IGNORECASE)
REVOKED_TAIL_RE = re.compile(r"\(\s*Revogad[oa] pel[oa] [^)]*\)\s*$", re.IGNORECASE)


@dataclass
class Chunk:
    id: str
    source_id: str
    source_title: str
    url: str
    article: str
    part: int
    heading: str
    content: str

    def label(self) -> str:
        return f"{self.source_title}, art. {self.article}"

    def embedding_text(self) -> str:
        # Context first, so a short paragraph still carries what it is about.
        return f"{self.label()} ({self.heading})\n{self.content}"

    def to_dict(self) -> dict:
        return asdict(self)


def read_html(source: Source) -> str:
    raw = source.path.read_text(encoding=source.encoding)
    if source.kind == "bcb-json":
        return json.loads(raw)["conteudo"][0]["Texto"]
    return raw


def html_to_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    # Planalto keeps revoked wording in <strike>; it is no longer law.
    for tag in soup.find_all(["strike", "s", "del"]):
        tag.decompose()
    lines = []
    for block in soup.find_all(["p", "h1", "h2", "h3", "h4", "div"]):
        if block.find(["p", "div"]):
            continue  # only leaf blocks, so no text is read twice
        text = " ".join(block.get_text(" ").split())
        if text:
            lines.append(text)
    return lines


def lines_to_chunks(lines: list[str], source: Source, max_chars: int = 1500) -> list[Chunk]:
    stops = [re.compile(p) for p in source.stop_patterns]
    articles: list[tuple[str, str, list[str]]] = []  # (label, heading, lines)
    heading_parts: dict[str, str] = {}

    open_level = None  # a heading like "CAPÍTULO III" whose title is on the next line
    for line in lines:
        if any(p.search(line) for p in stops):
            break
        if HEADING_RE.match(line):
            level = line.split()[0].upper()
            if level == "CAPÍTULO":
                heading_parts = {}
            heading_parts[level] = line
            open_level = level if len(line.split()) == 2 else None
            continue
        if open_level and not ARTICLE_RE.match(line):
            heading_parts[open_level] += " " + line
            open_level = None
            continue
        open_level = None
        match = ARTICLE_RE.match(line)
        if match:
            label = match["num"] + (f"-{match['letter']}" if match["letter"] else "")
            heading = " / ".join(heading_parts.values())
            articles.append((label, heading, [f"Art. {label}. {line[match.end():]}".rstrip()]))
        elif articles:
            articles[-1][2].append(line)
        # Lines before the first article (preamble) are dropped.

    chunks: list[Chunk] = []
    for label, heading, body in articles:
        caput = body[0].removeprefix(f"Art. {label}.").strip()
        if EMPTY_CAPUT_RE.match(caput) or REVOKED_TAIL_RE.search(caput):
            continue  # vetoed or revoked: no longer law
        for part, text in enumerate(_split(body, max_chars, label), start=1):
            chunks.append(
                Chunk(
                    id=f"{source.id}:art-{label}" + (f"#{part}" if part > 1 else ""),
                    source_id=source.id,
                    source_title=source.title,
                    url=source.url,
                    article=label,
                    part=part,
                    heading=heading,
                    content=text,
                )
            )
    return chunks


def _split(body: list[str], max_chars: int, label: str) -> list[str]:
    parts, current = [], []
    for line in body:
        if current and sum(len(x) + 1 for x in current) + len(line) > max_chars:
            parts.append("\n".join(current))
            current = [f"(continuação do art. {label})"]
        current.append(line)
    parts.append("\n".join(current))
    return parts


def parse_source(source: Source, max_chars: int = 1500) -> list[Chunk]:
    return lines_to_chunks(html_to_lines(read_html(source)), source, max_chars)
