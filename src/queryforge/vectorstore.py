"""
Vector store.

Holds embedded documents and answers "which documents are most similar to this
query?". The default ``InMemoryVectorStore`` is a transparent NumPy cosine-similarity
index — perfect for a portfolio because the mechanics are visible and it needs no
server. ``ChromaVectorStore`` is provided as the production swap-in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Document:
    """A retrievable chunk plus its metadata."""

    id: str
    text: str
    kind: str  # "table" | "column" | "example"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    document: Document
    score: float


class InMemoryVectorStore:
    """Brute-force cosine similarity over a small set of documents."""

    def __init__(self) -> None:
        self._docs: list[Document] = []
        self._matrix: np.ndarray | None = None

    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        if len(docs) != vectors.shape[0]:
            raise ValueError("docs and vectors length mismatch")
        self._docs.extend(docs)
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def search(self, query_vec: np.ndarray, k: int = 5, kind: str | None = None) -> list[Hit]:
        if self._matrix is None or not self._docs:
            return []
        q = query_vec.reshape(1, -1)
        scores = (self._matrix @ q.T).ravel()  # vectors are L2-normalized -> cosine
        order = np.argsort(-scores)
        hits: list[Hit] = []
        for idx in order:
            doc = self._docs[idx]
            if kind and doc.kind != kind:
                continue
            hits.append(Hit(document=doc, score=float(scores[idx])))
            if len(hits) >= k:
                break
        return hits

    def __len__(self) -> int:
        return len(self._docs)


class ChromaVectorStore:  # pragma: no cover - optional production backend
    """Persistent vector store backed by ChromaDB. Requires the ``prod`` extra."""

    def __init__(self, collection: str = "queryforge", persist_dir: str | None = None):
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "chromadb not installed. Run `pip install -e '.[prod]'` "
                "or use the in-memory store."
            ) from exc
        client = (
            chromadb.PersistentClient(path=persist_dir)
            if persist_dir
            else chromadb.EphemeralClient()
        )
        self._col = client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, docs: list[Document], vectors: np.ndarray) -> None:
        self._col.add(
            ids=[d.id for d in docs],
            embeddings=[v.tolist() for v in vectors],
            documents=[d.text for d in docs],
            metadatas=[{"kind": d.kind, **d.metadata} for d in docs],
        )

    def search(self, query_vec: np.ndarray, k: int = 5, kind: str | None = None) -> list[Hit]:
        where = {"kind": kind} if kind else None
        res = self._col.query(query_embeddings=[query_vec.tolist()], n_results=k, where=where)
        hits: list[Hit] = []
        for doc_id, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            kind_val = meta.pop("kind", "")
            hits.append(
                Hit(
                    document=Document(id=doc_id, text=text, kind=kind_val, metadata=meta),
                    score=1.0 - float(dist),
                )
            )
        return hits


def build_vector_store(kind: str = "memory", **kwargs):
    kind = kind.lower()
    if kind in ("memory", "inmemory", "numpy"):
        return InMemoryVectorStore()
    if kind in ("chroma", "chromadb"):
        return ChromaVectorStore(**kwargs)
    raise ValueError(f"Unknown vector store kind: {kind!r}")
