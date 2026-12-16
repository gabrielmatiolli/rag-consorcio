"""Command line: download, ingest, search and ask."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

from .config import settings
from .sources import RAW_DIR, SOURCES


def cmd_download(_: argparse.Namespace) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        req = urllib.request.Request(source.download_url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):  # planalto.gov.br often resets the first connection
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    source.path.write_bytes(resp.read())
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        print(f"{source.id}: {source.path.stat().st_size} bytes -> {source.path}")


def cmd_chunks(args: argparse.Namespace) -> None:
    from .parse import parse_source

    for source in SOURCES:
        for chunk in parse_source(source):
            print(json.dumps(chunk.to_dict(), ensure_ascii=False), file=args.out)


def cmd_ingest(_: argparse.Namespace) -> None:
    from . import embed, store
    from .parse import parse_source

    chunks = [c for s in SOURCES for c in parse_source(s)]
    print(f"{len(chunks)} chunks; embedding with {settings.embedding_model}...")
    vectors = embed.embed_passages([c.embedding_text() for c in chunks])
    with store.connect() as conn:
        store.reset(conn, embed.dimension())
        store.insert(conn, chunks, vectors)
    print("done")


def cmd_search(args: argparse.Namespace) -> None:
    from . import retrieve, store

    with store.connect() as conn:
        for r in retrieve.search(conn, args.question, mode=args.mode):
            print(f"{r['id']:<24} {r['content'][:110].replace(chr(10), ' ')}")


def cmd_ask(args: argparse.Namespace) -> None:
    from . import retrieve, store
    from .answer import answer

    with store.connect() as conn:
        chunks = retrieve.search(conn, args.question)
    result = answer(args.question, chunks)
    print(result.text)
    print()
    for c in result.citations:
        print(f"- {c.title}: \"{c.cited_text[:120]}\"")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(required=True)

    sub.add_parser("download", help="baixa os textos oficiais").set_defaults(func=cmd_download)

    p = sub.add_parser("chunks", help="mostra os trechos gerados, em JSONL")
    p.add_argument("--out", type=argparse.FileType("w", encoding="utf-8"), default=sys.stdout)
    p.set_defaults(func=cmd_chunks)

    sub.add_parser("ingest", help="gera os embeddings e grava no Postgres").set_defaults(func=cmd_ingest)

    p = sub.add_parser("search", help="só a busca, sem chamar o Claude")
    p.add_argument("question")
    p.add_argument("--mode", default="hybrid+rerank",
                   choices=["vector", "keyword", "hybrid", "hybrid+rerank"])
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="busca e responde com citações")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
