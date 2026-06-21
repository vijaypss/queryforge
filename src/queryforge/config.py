"""Runtime configuration, driven by environment variables (12-factor style)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    embedder: str = os.getenv("QF_EMBEDDER", "tfidf")          # tfidf | sbert
    vector_store: str = os.getenv("QF_VECTOR_STORE", "memory")  # memory | chroma
    llm_provider: str = os.getenv("QF_LLM_PROVIDER", "heuristic")  # heuristic|anthropic|openai
    llm_model: str = os.getenv("QF_LLM_MODEL", "claude-opus-4-8")
    llm_max_tokens: int = int(os.getenv("QF_LLM_MAX_TOKENS", "4096"))
    top_tables: int = int(os.getenv("QF_TOP_TABLES", "5"))
    top_columns: int = int(os.getenv("QF_TOP_COLUMNS", "8"))
    top_examples: int = int(os.getenv("QF_TOP_EXAMPLES", "3"))
    sqlite_dir: str = os.getenv("QF_SQLITE_DIR", "data/db")

    @classmethod
    def load(cls) -> "Settings":
        return cls()
