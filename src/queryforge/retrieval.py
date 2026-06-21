"""
Retrieval (the "R" in RAG).

Why retrieval matters here: naive text-to-SQL stuffs the *entire* schema into the
prompt. That breaks down on real databases with hundreds of tables — you blow the
context window, costs balloon, and the model gets distracted by irrelevant tables.

Instead we:
  1. Turn every table, column, and curated example into a small text "document".
  2. Embed and index them once.
  3. At query time, embed the user's question and retrieve only the handful of
     tables/columns/examples that are actually relevant.

That retrieved context is what we hand to the LLM — focused, cheap, and scalable.
"""
from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder
from .schema import SchemaSpec
from .vectorstore import Document, InMemoryVectorStore


@dataclass
class RetrievedContext:
    """Everything the generator needs, retrieved for one question."""

    tables: list[str]
    table_docs: list[str]
    column_docs: list[str]
    examples: list[tuple[str, str]]  # (question, query)


class Indexer:
    """Builds retrievable documents from a SchemaSpec and indexes them."""

    def __init__(self, embedder: Embedder, store=None):
        self.embedder = embedder
        self.store = store if store is not None else InMemoryVectorStore()

    @staticmethod
    def _documents(schema: SchemaSpec) -> list[Document]:
        docs: list[Document] = []
        for t in schema.tables:
            docs.append(
                Document(id=f"table::{t.name}", text=t.to_document(), kind="table",
                         metadata={"table": t.name})
            )
            for c in t.columns:
                docs.append(
                    Document(id=f"col::{t.name}.{c.name}", text=c.to_document(t.name),
                             kind="column", metadata={"table": t.name, "column": c.name})
                )
        for i, ex in enumerate(schema.examples):
            docs.append(
                Document(id=f"ex::{i}", text=ex.question, kind="example",
                         metadata={"question": ex.question, "query": ex.query})
            )
        return docs

    def index(self, schema: SchemaSpec) -> "Indexer":
        docs = self._documents(schema)
        corpus = [d.text for d in docs] + [t.to_document() for t in schema.tables]
        # TF-IDF needs fitting; pretrained embedders treat fit() as a no-op.
        self.embedder.fit(corpus)
        vectors = self.embedder.encode([d.text for d in docs])
        self.store.add(docs, vectors)
        return self


class Retriever:
    """Retrieves the most relevant schema context for a question."""

    def __init__(self, embedder: Embedder, store, schema: SchemaSpec):
        self.embedder = embedder
        self.store = store
        self.schema = schema

    def retrieve(
        self,
        question: str,
        top_tables: int = 5,
        top_columns: int = 8,
        top_examples: int = 3,
    ) -> RetrievedContext:
        qv = self.embedder.encode([question])[0]

        table_hits = self.store.search(qv, k=top_tables, kind="table")
        column_hits = self.store.search(qv, k=top_columns, kind="column")
        example_hits = self.store.search(qv, k=top_examples, kind="example")

        # Union of tables that are directly relevant OR own a relevant column.
        tables: list[str] = []
        for h in table_hits:
            tables.append(h.document.metadata["table"])
        for h in column_hits:
            tbl = h.document.metadata["table"]
            if tbl not in tables:
                tables.append(tbl)

        # Always include tables referenced by FKs of selected tables so joins work.
        tables = self._expand_with_fk_targets(tables)

        examples = [
            (h.document.metadata["question"], h.document.metadata["query"])
            for h in example_hits
        ]

        return RetrievedContext(
            tables=tables,
            table_docs=[h.document.text for h in table_hits],
            column_docs=[h.document.text for h in column_hits],
            examples=examples,
        )

    def _expand_with_fk_targets(self, tables: list[str]) -> list[str]:
        out = list(tables)
        for tname in tables:
            t = self.schema.table(tname)
            if not t:
                continue
            for col in t.columns:
                if col.references:
                    target = col.references.split(".")[0]
                    if target not in out:
                        out.append(target)
        return out
