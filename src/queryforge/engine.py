"""
QueryForge engine — the orchestrator.

Pipeline:  question
              -> Retriever.retrieve()        (RAG: focused schema + examples)
              -> Generator.generate()         (LLM or heuristic; validates internally)
              -> [optional] auto-repair        (feed the DB/parse error back to the LLM)
              -> [optional] Executor.execute()

One ``QueryForge`` instance is bound to one schema (one database). Build several to
serve multiple domains — that's exactly what the demo and API do.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .embeddings import build_embedder
from .execution import ExecutionResult, MongoExecutor, SqliteExecutor
from .generators import (
    GenerationResult,
    HeuristicNoSqlGenerator,
    HeuristicSqlGenerator,
    LLMNoSqlGenerator,
    LLMSqlGenerator,
)
from .llm import build_llm
from .retrieval import Indexer, Retriever
from .schema import SchemaSpec, load_schema
from .vectorstore import build_vector_store


@dataclass
class QueryForgeResult:
    question: str
    backend: str
    generation: GenerationResult
    execution: ExecutionResult | None = None
    retrieved_tables: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "backend": self.backend,
            "ok": self.generation.ok and (self.execution is None or self.execution.ok),
            "query": self.generation.query,
            "explanation": self.generation.explanation,
            "strategy": self.generation.strategy,
            "retrieved_tables": self.retrieved_tables,
            "generation_error": self.generation.error,
            "result": asdict(self.execution) if self.execution else None,
        }


class QueryForge:
    def __init__(self, schema: SchemaSpec, settings: Settings | None = None, executor=None):
        self.schema = schema
        self.settings = settings or Settings.load()

        embedder = build_embedder(self.settings.embedder)
        store = build_vector_store(self.settings.vector_store)
        Indexer(embedder, store).index(schema)
        self.retriever = Retriever(embedder, store, schema)

        self.generator = self._build_generator()
        self.executor = executor

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_yaml(cls, path: str | Path, settings: Settings | None = None,
                  executor=None) -> "QueryForge":
        return cls(load_schema(path), settings=settings, executor=executor)

    def _build_generator(self):
        provider = self.settings.llm_provider.lower()
        is_sql = self.schema.backend == "sql"
        if provider == "heuristic":
            return HeuristicSqlGenerator() if is_sql else HeuristicNoSqlGenerator()
        llm = build_llm(provider, model=self.settings.llm_model,
                        max_tokens=self.settings.llm_max_tokens)
        return LLMSqlGenerator(llm) if is_sql else LLMNoSqlGenerator(llm)

    # -------------------------------------------------------------------- public
    def attach_sqlite(self, db_path: str) -> "QueryForge":
        self.executor = SqliteExecutor(db_path)
        return self

    def attach_mongo(self, client=None, db_name: str = "queryforge") -> "QueryForge":
        self.executor = MongoExecutor(client=client, db_name=db_name)
        return self

    def ask(self, question: str, execute: bool = True, repair: bool = True) -> QueryForgeResult:
        ctx = self.retriever.retrieve(
            question,
            top_tables=self.settings.top_tables,
            top_columns=self.settings.top_columns,
            top_examples=self.settings.top_examples,
        )
        gen = self.generator.generate(question, ctx, self.schema)

        exec_result: ExecutionResult | None = None
        if gen.ok and execute and self.executor is not None:
            exec_result = self.executor.execute(gen.query)
            if not exec_result.ok and repair and gen.strategy == "llm":
                gen, exec_result = self._attempt_repair(question, ctx, gen, exec_result)

        return QueryForgeResult(
            question=question, backend=self.schema.backend,
            generation=gen, execution=exec_result, retrieved_tables=ctx.tables,
        )

    # ------------------------------------------------------------------- repair
    def _attempt_repair(self, question, ctx, gen, exec_result):
        """Feed the execution error back to the LLM once for a corrected query."""
        repair_q = (
            f"{question}\n\nThe previous query failed with error: "
            f"{exec_result.error}. Previous query: {gen.query}. Fix it."
        )
        repaired = self.generator.generate(repair_q, ctx, self.schema)
        if repaired.ok and self.executor is not None:
            new_exec = self.executor.execute(repaired.query)
            if new_exec.ok:
                repaired.explanation += " (auto-repaired)"
                return repaired, new_exec
        return gen, exec_result
