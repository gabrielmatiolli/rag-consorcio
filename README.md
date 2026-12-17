# rag-consorcio

Question answering over Brazilian consortium rules (*consórcio*), with a citation to the exact article for every claim.

It answers from two public norms: the Consortium Law (Lei nº 11.795/2008) and the Central Bank resolution that regulates consortium groups (Resolução BCB nº 285/2023). Ask *"Se eu desistir do consórcio, recebo o que paguei?"* and the answer comes back in plain Portuguese, each sentence tied to the article it came from.

![The web page answering a question with qwen2.5:7b: the answer streams in, cites art. 7 of Resolução BCB 285/2023, and clicking the citation opens the article](docs/demo.gif)

*Recorded on the local model (qwen2.5:7b, 4 GB GPU). The part where the model writes is shown 3× faster; the full answer took 23 s.*

## How it works

```
question
  -> hybrid search in Postgres
       vector search (pgvector, multilingual-e5, local)
       keyword search (Postgres full-text, Portuguese, IDF-weighted)
       fused with Reciprocal Rank Fusion
  -> reranking with a multilingual cross-encoder (mMiniLM, local)
  -> Claude answers from the top passages, sent as search_result blocks with citations on
     (or a local model through Ollama, citing numbered passages)
  -> answer + the articles it cited
```

- **One chunk per article.** Legal text already has a unit a person can check. Each article keeps its paragraphs and items, its chapter heading and an id like `res-bcb-285:art-32`. Long articles are split at line boundaries and keep their label. Revoked wording (struck through on the official site), vetoed and revoked articles are dropped.
- **Keyword search that ignores filler.** Postgres `ts_rank` counts occurrences, so words that appear in almost every article ("consórcio", "administradora") decided the ranking. Each query word is weighted by how rare it is in the corpus (IDF), and the score is divided by the chunk's vocabulary size so long articles don't win by length alone.
- **Hybrid search.** Vector search finds paraphrases ("desistir" finds the article on *exclusão do consorciado*); keyword search finds exact terms ("lance embutido", "FGTS"). RRF merges the two lists without calibrating their scores.
- **Citations checked by the API.** Passages go to Claude as `search_result` blocks, so the citations in the answer point to text that was actually sent. The prompt tells it to say when the passages don't answer the question instead of filling in from memory.
- **Embeddings and reranking run locally**, so a search costs nothing; only the final answer calls the Claude API.

## Running it

Requirements: Python 3.11+, Docker, and either Claude API credentials (`ant auth login`, or set `ANTHROPIC_API_KEY`) or [Ollama](https://ollama.com) for a free local model.

```bash
docker compose up -d                 # Postgres 17 + pgvector
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

rag ingest                           # parse, embed and store (first run downloads the models)
rag search "posso usar FGTS no lance?" --mode hybrid
rag ask "Se eu desistir do consórcio, recebo de volta o que paguei?"

uvicorn rag_consorcio.api:app --reload   # web page at http://localhost:8000, plus POST /ask, POST /search, GET /health
```

To answer with a local model instead of Claude (no API cost):

```bash
ollama pull qwen2.5:7b   # or qwen2.5:3b on smaller GPUs
LLM_PROVIDER=ollama rag ask "Posso usar o FGTS para dar lance?"
```

### Web page

`uvicorn rag_consorcio.api:app` serves a single page at http://localhost:8000. It shows:

- the answer while the model writes it (`POST /ask/stream`, server-sent events), with each `[n]` as a button that opens the cited article;
- the six passages that were sent to the model, with the rank each one got in vector search and in keyword search and its reranker score, so you can see why a passage was picked;
- a search-mode selector, to compare vector, keyword and hybrid search on the same question.

The page is one HTML file with no build step (`src/rag_consorcio/static/index.html`). With `LLM_PROVIDER=ollama` on a 4 GB GPU, the first question takes over a minute while the models load; after that, search takes a few seconds and the 7B model writes 2 to 3 words a second, because part of it runs on the CPU. With Claude the answer arrives in one piece, not streamed.

The official texts are already in `data/raw` (see `data/SOURCES.md`); `rag download` fetches them again. `rag chunks` prints the chunks as JSONL without touching the database.

## Evaluation

`eval/questions.jsonl` has 29 questions written in everyday language, each with the articles that answer it. Two are deliberately outside the norms (interest rates of a specific bank, which administrator is cheapest), to check that the assistant declines.

```bash
python eval/retrieval.py   # local, no API cost: hit@5, recall@5 and MRR per search mode
python eval/answers.py     # one model call per question: citation hit, citation precision, abstention
python eval/answers.py --rescore   # re-score saved answers after changing the rules or labels
```

`retrieval.py` compares keyword-only, vector-only, hybrid and hybrid + rerank on the same questions, so each step has to earn its place. Results are written to `eval/results/`.

Retrieval on the 27 answerable questions, top 5 (run on 16/12/2026):

| Mode | hit@5 | recall@5 | MRR |
| --- | --- | --- | --- |
| keyword (IDF-weighted) | 0.70 | 0.65 | 0.55 |
| vector | 0.89 | 0.86 | 0.66 |
| hybrid (RRF) | 0.89 | 0.87 | 0.71 |
| hybrid + rerank (mMiniLM, default) | **0.96** | **0.96** | 0.77 |
| hybrid + rerank (bge-reranker-v2-m3) | **0.96** | **0.96** | **0.93** |

The first keyword version (plain `ts_rank_cd` over all query words) scored 0.37 hit@5 and dragged hybrid down to 0.70, below vector alone; weighting words by rarity fixed that. The one question no mode answers is *"Se eu desistir do consórcio, recebo o que paguei?"*: the norms say *exclusão* and *restituição*, never *desistir*.

The two rerankers find the same articles; the larger one ranks them higher. Since Claude reads the top 6 passages, recall matters more than first place for the final answer, so the default is the small model: on a 4-core laptop CPU it reranks 30 candidates in about 4 s, against about 40 s for bge-reranker-v2-m3 (both with batches of 4, which pad less than the default 32). Set `RERANKER_MODEL=BAAI/bge-reranker-v2-m3` to use the larger one; int8 quantization gave no speedup on this CPU.

### Answers with local models

`LLM_PROVIDER=ollama` on a GTX 1650 Super (4 GB), same 29 questions and retrieval, run on 16/12/2026:

| Metric | qwen2.5:3b | qwen2.5:7b |
| --- | --- | --- |
| Citation hit (cites an expected article and doesn't claim the passages are silent) | 0.56 (15 of 27) | 0.81 (22 of 27) |
| Answerable questions where it said the passages don't answer | 0.44 (12 of 27) | 0.15 (4 of 27) |
| Out-of-scope questions it declined without citing | 2 of 2 | 1 of 2 |
| Citations to passages that weren't sent | 0 | 0 |
| Time for the 29 questions | 21 min | 26 min |

Retrieval puts the right article in the top 6 for 26 of the 27 questions, so the gap is the model. The 3B often cites the right passage and then says it isn't there. The 7B mostly answers, but three of its four "not covered" answers (q12, q15, q26) then explain the cited article correctly; the strict rule counts them as failures, a looser reading would put it near 0.93. On q29 it declined but still cited a passage, so it is not counted as an abstention. The 7B doesn't fit fully in 4 GB of VRAM and partly runs on the CPU. Answers are in `eval/results/answers-ollama-<model>.json`, and reading them is part of the evaluation. The Claude path (`LLM_PROVIDER=claude`, the default) has not been evaluated yet.

While writing this up, reading the answers showed that q24's expected articles missed art. 27 §3 of the law, which also allows charging the administration fee in advance; the label was fixed and every number above uses the corrected set.

## Project layout

```
src/rag_consorcio/
  sources.py    the two norms and where they come from
  parse.py      official HTML -> one chunk per article
  embed.py      local embeddings and reranker
  store.py      Postgres schema, vector and keyword search
  retrieve.py   RRF fusion and reranking
  answer.py     Claude call with search_result blocks and citations
  answer_local.py  Ollama call with numbered-passage citations
  api.py        FastAPI: the page, /ask, /ask/stream (server-sent events), /search
  static/       the web page, one HTML file
  cli.py        rag download | chunks | ingest | search | ask
eval/           questions and evaluation scripts
tests/          parser, fusion, answer and API tests (no database or model needed)
```

## Limits

This is information about the norms, not legal advice. It covers only the two texts above: contracts, other BCB rules and court decisions are out of scope.

## Stack

Python · Claude API (Anthropic SDK) · Ollama · PostgreSQL · pgvector · sentence-transformers · FastAPI · Docker
