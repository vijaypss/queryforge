"""
Embedding backends.

Embeddings turn schema descriptions and few-shot examples into vectors so we can
retrieve the most relevant ones for a given question. Two backends ship here:

* ``TfidfEmbedder`` (default) — pure scikit-learn, no model download, no GPU.
  Fast, deterministic, and good enough to demo the full RAG flow offline. It must
  be ``fit`` on the corpus before use.

* ``SentenceTransformerEmbedder`` (optional) — wraps ``sentence-transformers`` for
  real semantic embeddings. Install the ``prod`` extra to use it. This is what
  you'd run in production.

Both implement the same tiny ``Embedder`` protocol, so the rest of the system
doesn't care which one is active. Swapping is a one-line config change.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def fit(self, corpus: list[str]) -> "Embedder": ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class TfidfEmbedder:
    """Deterministic TF-IDF embedder. No external model required."""

    def __init__(self, max_features: int = 4096):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self._fitted = False

    def fit(self, corpus: list[str]) -> "TfidfEmbedder":
        self._vec.fit(corpus)
        self._fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fit() on the corpus first.")
        mat = self._vec.transform(texts).toarray().astype("float32")
        return _l2_normalize(mat)


class SentenceTransformerEmbedder:
    """Semantic embeddings via sentence-transformers (optional dependency)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional path
            raise ImportError(
                "sentence-transformers is not installed. Run "
                "`pip install -e '.[prod]'` or set EMBEDDER=tfidf."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def fit(self, corpus: list[str]) -> "SentenceTransformerEmbedder":
        # No fitting needed for a pretrained model.
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")


def build_embedder(kind: str = "tfidf", **kwargs) -> Embedder:
    kind = kind.lower()
    if kind in ("tfidf", "tf-idf"):
        return TfidfEmbedder(**kwargs)
    if kind in ("sbert", "sentence-transformers", "st"):
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder kind: {kind!r}")
