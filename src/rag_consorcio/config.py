import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag_consorcio"
    )
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    # Small multilingual cross-encoder: ~4 s per question on a 4-core CPU. The
    # larger BAAI/bge-reranker-v2-m3 ranks better (MRR 0.93 vs 0.77) but takes ~40 s.
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    # Small batches pad less: candidates differ a lot in length (68 to 412 tokens).
    rerank_batch_size: int = int(os.getenv("RERANK_BATCH_SIZE", "4"))
    # "claude" (Anthropic API) or "ollama" (local model, no API cost).
    llm_provider: str = os.getenv("LLM_PROVIDER", "claude")
    claude_model: str = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    effort: str = os.getenv("CLAUDE_EFFORT", "medium")
    top_k: int = int(os.getenv("TOP_K", "6"))
    candidates: int = int(os.getenv("CANDIDATES", "30"))
    # Divide keyword scores by the chunk's vocabulary size (see store.keyword_search).
    keyword_length_norm: bool = os.getenv("KEYWORD_LENGTH_NORM", "1") == "1"


settings = Settings()
