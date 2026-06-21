"""
Query generators.

Two generation strategies share one interface (``generate``):

* LLM-backed (``LLMSqlGenerator`` / ``LLMNoSqlGenerator``) — production path. Builds
  the RAG prompt, calls the LLM, parses JSON, validates and (for SQL) transpiles.

* Heuristic (``HeuristicSqlGenerator`` / ``HeuristicNoSqlGenerator``) — offline path.
  A small rule-based engine that handles common patterns (count, list, top-N,
  simple filters) using only the retrieved schema. It needs no API key, so the
  full pipeline — retrieve -> generate -> validate -> execute — is demoable
  anywhere. Plug in a real LLM for genuine natural-language understanding.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLMClient
from .prompts import (
    build_user_prompt,
    nosql_system_prompt,
    parse_llm_json,
    sql_system_prompt,
)
from .retrieval import RetrievedContext
from .schema import SchemaSpec
from .validation import validate_mongo, validate_sql


@dataclass
class GenerationResult:
    ok: bool
    query: str | dict = ""
    explanation: str = ""
    tables: list[str] = field(default_factory=list)
    backend: str = "sql"
    strategy: str = "llm"
    error: str | None = None
    raw: str = ""


# --------------------------------------------------------------------------- LLM
class LLMSqlGenerator:
    strategy = "llm"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, question: str, ctx: RetrievedContext, schema: SchemaSpec) -> GenerationResult:
        system = sql_system_prompt(schema.dialect)
        user = build_user_prompt(question, ctx, schema)
        raw = self.llm.complete(system, user)
        try:
            payload = parse_llm_json(raw)
        except Exception as exc:
            return GenerationResult(ok=False, backend="sql", error=f"Bad JSON from model: {exc}", raw=raw)

        sql = str(payload.get("query", "")).strip()
        val = validate_sql(sql, dialect=schema.dialect)
        if not val.ok:
            return GenerationResult(ok=False, backend="sql", query=sql, error=val.error, raw=raw)
        return GenerationResult(
            ok=True, backend="sql", query=val.query,
            explanation=payload.get("explanation", ""),
            tables=payload.get("tables", ctx.tables), raw=raw,
        )


class LLMNoSqlGenerator:
    strategy = "llm"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, question: str, ctx: RetrievedContext, schema: SchemaSpec) -> GenerationResult:
        system = nosql_system_prompt()
        user = build_user_prompt(question, ctx, schema)
        raw = self.llm.complete(system, user)
        try:
            payload = parse_llm_json(raw)
        except Exception as exc:
            return GenerationResult(ok=False, backend="nosql", error=f"Bad JSON from model: {exc}", raw=raw)

        query = payload.get("query", {})
        val = validate_mongo(query)
        if not val.ok:
            return GenerationResult(ok=False, backend="nosql", query=query, error=val.error, raw=raw)
        return GenerationResult(
            ok=True, backend="nosql", query=val.query,
            explanation=payload.get("explanation", ""),
            tables=payload.get("tables", ctx.tables), raw=raw,
        )


# ----------------------------------------------------------------------- offline
_NUM_WORDS = {"five": 5, "ten": 10, "three": 3, "twenty": 20, "two": 2, "four": 4}

# Generic adjective/verb -> concept hints. Matched against each column's NAME and
# its (domain-specific) DESCRIPTION, so this stays domain-agnostic.
_CONCEPT_SYNONYMS = {
    "price": ["expensive", "cheap", "cheapest", "costly", "cost", "pricey", "priciest", "price"],
    "salary": ["paid", "pay", "salary", "wage", "compensation", "earning"],
    "views": ["viewed", "views", "popular", "trending", "watched"],
    "followers": ["followed", "followers", "popular"],
    "rating": ["rated", "rating", "best", "worst", "top rated"],
    "total": ["valuable", "biggest order", "largest order", "revenue", "spend"],
    "stock": ["stocked", "inventory", "available"],
    "date": ["recent", "latest", "newest", "oldest", "earliest"],
}


def _question_concepts(question: str) -> set[str]:
    ql = question.lower()
    concepts = set()
    for concept, words in _CONCEPT_SYNONYMS.items():
        if any(w in ql for w in words):
            concepts.add(concept)
    return concepts


def _pick_table(question: str, ctx: RetrievedContext, schema: SchemaSpec):
    """Prefer a retrieved table whose name is mentioned in the question."""
    candidates = ctx.tables or schema.table_names()
    if not candidates:
        return None
    ql = question.lower()
    for name in candidates:
        token = name.lower()
        if token in ql or token.rstrip("s") in ql:
            return schema.table(name)
    return schema.table(candidates[0])


def _score_column(col, question: str, concepts: set[str]) -> int:
    ql = question.lower()
    blob = f"{col.name} {col.description}".lower()
    score = 0
    token = col.name.lower().replace("_", " ")
    if token in ql or col.name.lower() in ql:
        score += 3
    for concept in concepts:
        if concept in blob:
            score += 2
    return score


def _find_column(table, question: str):
    """Best-effort match of a question to a column (name or description or concept)."""
    concepts = _question_concepts(question)
    scored = [(_score_column(c, question, concepts), c) for c in table.columns]
    scored = [s for s in scored if s[0] > 0]
    if not scored:
        return None
    scored.sort(key=lambda s: s[0], reverse=True)
    return scored[0][1]


def _numeric_order_column(table, question: str):
    """Pick a sensible numeric column to ORDER BY for top-N queries."""
    numeric = [c for c in table.columns
               if any(t in c.type.lower() for t in ("int", "real", "float", "numeric", "double"))
               and c.name.lower() != "id" and not c.name.lower().endswith("_id")]
    if not numeric:
        return table.columns[-1]
    concepts = _question_concepts(question)
    scored = sorted(numeric, key=lambda c: _score_column(c, question, concepts), reverse=True)
    return scored[0]


def _wanted_limit(question: str) -> int | None:
    m = re.search(r"\b(?:top|first|last)\s+(\d+)\b", question.lower())
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\s+(?:most|highest|cheapest|largest|best|top)\b", question.lower())
    if m2:
        return int(m2.group(1))
    for word, n in _NUM_WORDS.items():
        if word in question.lower() and re.search(r"\b(top|most|highest|cheapest|best)\b", question.lower()):
            return n
    return None


class HeuristicSqlGenerator:
    strategy = "heuristic"

    def generate(self, question: str, ctx: RetrievedContext, schema: SchemaSpec) -> GenerationResult:
        table = _pick_table(question, ctx, schema)
        if table is None:
            return GenerationResult(ok=False, backend="sql", error="No table matched the question.")

        ql = question.lower()
        limit = _wanted_limit(question)
        # "most expensive / highest / largest" implies a descending top-N even
        # without an explicit number.
        if not limit and re.search(
            r"\b(most|highest|largest|top|biggest|expensive|cheapest|lowest|smallest|best|worst)\b", ql
        ):
            limit = 5

        if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", ql):
            sql = f"SELECT COUNT(*) AS total FROM {table.name}"
            expl = f"Counts all rows in {table.name}."
        elif limit:
            order_col = _numeric_order_column(table, question)
            direction = "ASC" if re.search(
                r"(cheap|lowest|smallest|least|oldest|earliest|worst|ascending)", ql
            ) else "DESC"
            sql = (f"SELECT * FROM {table.name} "
                   f"ORDER BY {order_col.name} {direction} LIMIT {limit}")
            expl = f"Top {limit} rows of {table.name} ordered by {order_col.name} ({direction})."
        else:
            sql = f"SELECT * FROM {table.name} LIMIT 50"
            expl = f"Lists rows from {table.name}."

        # Optional simple equality filter: "... where <col> is/= <value>"
        col = _find_column(table, question)
        m = re.search(r"(?:is|=|equals?|named|called)\s+([\w@.\-]+)", ql)
        if col and m and "how many" not in ql and not _wanted_limit(question):
            value = m.group(1)
            quoted = value if value.isdigit() else f"'{value}'"
            sql = f"SELECT * FROM {table.name} WHERE {col.name} = {quoted} LIMIT 50"
            expl = f"Rows in {table.name} where {col.name} = {value}."

        val = validate_sql(sql, dialect=schema.dialect)
        if not val.ok:
            return GenerationResult(ok=False, backend="sql", query=sql, error=val.error)
        return GenerationResult(ok=True, backend="sql", query=val.query, explanation=expl,
                                tables=[table.name], strategy=self.strategy)


class HeuristicNoSqlGenerator:
    strategy = "heuristic"

    def generate(self, question: str, ctx: RetrievedContext, schema: SchemaSpec) -> GenerationResult:
        table = _pick_table(question, ctx, schema)
        if table is None:
            return GenerationResult(ok=False, backend="nosql", error="No collection matched.")

        ql = question.lower()
        limit = _wanted_limit(question)
        col = _find_column(table, question)
        m = re.search(r"(?:is|=|equals?|named|called)\s+([\w@.\-]+)", ql)

        if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", ql):
            query = {"collection": table.name, "operation": "count", "filter": {}}
            expl = f"Counts documents in {table.name}."
        else:
            filt: dict = {}
            if col and m:
                value = m.group(1)
                filt = {col.name: int(value) if value.isdigit() else value}
            query = {"collection": table.name, "operation": "find", "filter": filt,
                     "limit": limit or 50}
            expl = f"Finds documents in {table.name}" + (f" matching {filt}." if filt else ".")

        val = validate_mongo(query)
        if not val.ok:
            return GenerationResult(ok=False, backend="nosql", query=query, error=val.error)
        return GenerationResult(ok=True, backend="nosql", query=val.query, explanation=expl,
                                tables=[table.name], strategy=self.strategy)
