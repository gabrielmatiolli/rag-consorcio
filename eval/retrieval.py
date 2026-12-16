"""Retrieval metrics for each search mode. Runs locally: no API calls, no cost.

    python eval/retrieval.py

For every answerable question, checks whether the expected articles appear in
the top k results. Reports hit@k (at least one expected article found),
recall@k (share of expected articles found) and MRR (how high the first one is).
"""

import sys

from common import article_id, load_questions, save

from rag_consorcio import retrieve, store

MODES = ["keyword", "vector", "hybrid", "hybrid+rerank"]
K = 5


def evaluate(conn, mode: str, questions: list[dict]) -> dict:
    hits, recalls, rr, misses = 0, 0.0, 0.0, []
    for q in questions:
        found = [article_id(r["id"]) for r in retrieve.search(conn, q["question"], mode=mode, top_k=K)]
        expected = set(q["expected"])
        ranks = [i for i, a in enumerate(found, start=1) if a in expected]
        hits += bool(ranks)
        recalls += len(expected & set(found)) / len(expected)
        rr += 1 / ranks[0] if ranks else 0
        if not ranks:
            misses.append({"id": q["id"], "question": q["question"], "got": found})
    n = len(questions)
    return {"hit@5": hits / n, "recall@5": recalls / n, "mrr": rr / n, "misses": misses}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    # Optional: python eval/retrieval.py keyword hybrid   (skip the slow reranker)
    modes = sys.argv[1:] or MODES
    questions = [q for q in load_questions() if q["expected"]]
    results = {}
    with store.connect() as conn:
        for mode in modes:
            results[mode] = evaluate(conn, mode, questions)
    print(f"{len(questions)} perguntas com resposta na norma, k={K}\n")
    print(f"{'modo':<15}{'hit@5':>8}{'recall@5':>10}{'MRR':>8}")
    for mode, m in results.items():
        print(f"{mode:<15}{m['hit@5']:>8.2f}{m['recall@5']:>10.2f}{m['mrr']:>8.2f}")
    print(f"\nsalvo em {save('retrieval.json' if modes == MODES else 'retrieval-partial.json', results)}")


if __name__ == "__main__":
    main()
