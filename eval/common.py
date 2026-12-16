import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"


def load_questions() -> list[dict]:
    with open(EVAL_DIR / "questions.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def article_id(chunk_id: str) -> str:
    """'res-bcb-285:art-22#2' -> 'res-bcb-285:art-22' (parts of one article count as one)."""
    return chunk_id.split("#", 1)[0]


def save(name: str, data: dict) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
