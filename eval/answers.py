"""End-to-end check of the answers, with the backend in LLM_PROVIDER.

With "claude" it calls the Claude API once per question, so it costs money;
with "ollama" it runs locally for free.

    python eval/answers.py            # run every question
    python eval/answers.py --rescore  # re-score saved answers, no model calls

- Answerable questions: does the answer cite at least one expected article
  (citation hit), and what share of its citations point to an expected article
  (citation precision)?
- Questions the norms don't cover: does the answer avoid citing anything and say
  it can't answer? Both are scored by rule, with no second model as judge, so the
  numbers are cheap to reproduce; reading `results/answers.json` is still the
  real check.
"""

import json
import re
import sys
from dataclasses import asdict

from common import RESULTS_DIR, article_id, load_questions, save

from rag_consorcio import retrieve, store
from rag_consorcio.answer import answer
from rag_consorcio.config import settings

ABSTAIN_RE = re.compile(r"não respondem|nenhum (dos )?trechos?|não (é possível|consigo|há|traz|tratam|trata|contém|mencionam|menciona)|não (está|estão) (prevista|previsto|nos trechos)", re.IGNORECASE)


def score(row: dict) -> dict:
    """Scores one answer by rule. A citation only counts when the answer doesn't
    also say the passages don't cover the question: small models often cite the
    right article and then claim it is not there."""
    text, cited, expected = row["answer"]["text"], row["cited"], set(row["expected"])
    says_not_covered = bool(ABSTAIN_RE.search(text))
    if expected:
        row["says_not_covered"] = says_not_covered
        row["citation_hit"] = bool(expected & set(cited)) and not says_not_covered
        row["citation_precision"] = (
            sum(c in expected for c in cited) / len(cited) if cited and not says_not_covered else 0.0
        )
    else:
        row["abstained"] = not cited and says_not_covered
    return row


def summarize(rows: list[dict], provider: str, model: str) -> dict:
    answerable = [r for r in rows if r["expected"]]
    others = [r for r in rows if not r["expected"]]
    return {
        "citation_hit": sum(r["citation_hit"] for r in answerable) / len(answerable),
        "citation_precision": sum(r["citation_precision"] for r in answerable) / len(answerable),
        "false_not_covered": sum(r["says_not_covered"] for r in answerable) / len(answerable),
        "abstention": sum(r["abstained"] for r in others) / len(others) if others else None,
        "input_tokens": sum(r["answer"]["usage"].get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r["answer"]["usage"].get("output_tokens", 0) for r in rows),
        "invalid_citations": sum(r["answer"]["usage"].get("invalid_citations", 0) for r in rows),
        "provider": provider,
        "model": model,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    provider = settings.llm_provider
    model = settings.ollama_model if provider == "ollama" else settings.claude_model
    name = f"answers-{provider}-{model.replace(':', '-')}.json"

    if "--rescore" in sys.argv:
        # Re-apply the scoring rules and current labels to saved answers, without calling the model.
        labels = {q["id"]: q["expected"] for q in load_questions()}
        saved = json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
        rows = [score({**r, "expected": labels[r["id"]]}) for r in saved["rows"]]
        provider, model = saved["summary"]["provider"], saved["summary"]["model"]
    else:
        rows = []
        with store.connect() as conn:
            for q in load_questions():
                chunks = retrieve.search(conn, q["question"])
                title_to_article = {f"{c['source_title']}, art. {c['article']}": article_id(c["id"]) for c in chunks}
                result = answer(q["question"], chunks)
                cited = [title_to_article.get(c.title, c.title) for c in result.citations]
                row = score({"id": q["id"], "question": q["question"], "expected": q["expected"],
                             "cited": cited, "answer": asdict(result)})
                rows.append(row)
                print(q["id"], "ok" if row.get("citation_hit", row.get("abstained")) else "FALHOU", cited)

    summary = summarize(rows, provider, model)
    print("\n", summary)
    print(f"salvo em {save(name, {'summary': summary, 'rows': rows})}")


if __name__ == "__main__":
    main()
