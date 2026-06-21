"""
Validation & safety.

Anything an LLM generates is treated as untrusted. Before a query is allowed near a
database we:
  * parse it (catches syntax errors early and enables auto-repair),
  * confirm it is strictly read-only (no INSERT/UPDATE/DELETE/DDL, no Mongo writes),
  * (SQL) transpile it to the target dialect via sqlglot.

This is the layer that makes the project "production-grade" rather than a notebook
demo — the model is never trusted to be safe on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import expressions as exp

_FORBIDDEN_SQL = {
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create,
    exp.Alter, exp.TruncateTable,
}
_MONGO_READ_OPS = {"find", "aggregate", "count", "distinct"}


@dataclass
class ValidationResult:
    ok: bool
    query: str | dict
    error: str | None = None


def validate_sql(sql: str, dialect: str = "sqlite", source_dialect: str | None = None) -> ValidationResult:
    try:
        parsed = sqlglot.parse_one(sql, read=source_dialect)
    except Exception as exc:  # sqlglot.errors.ParseError and friends
        return ValidationResult(ok=False, query=sql, error=f"Parse error: {exc}")

    if parsed is None:
        return ValidationResult(ok=False, query=sql, error="Empty statement.")

    # Read-only enforcement: walk the whole tree.
    for node in parsed.walk():
        node = node[0] if isinstance(node, tuple) else node
        if type(node) in _FORBIDDEN_SQL:
            return ValidationResult(
                ok=False, query=sql,
                error=f"Refusing non-read-only statement: {type(node).__name__}.",
            )

    if not isinstance(parsed, (exp.Select, exp.Union, exp.Subquery, exp.With)):
        return ValidationResult(ok=False, query=sql, error="Only SELECT queries are allowed.")

    try:
        transpiled = parsed.sql(dialect=dialect, pretty=True)
    except Exception as exc:  # pragma: no cover
        return ValidationResult(ok=False, query=sql, error=f"Transpile error: {exc}")

    return ValidationResult(ok=True, query=transpiled)


def validate_mongo(query: dict) -> ValidationResult:
    if not isinstance(query, dict):
        return ValidationResult(ok=False, query=query, error="Mongo query must be an object.")
    op = query.get("operation")
    if op not in _MONGO_READ_OPS:
        return ValidationResult(
            ok=False, query=query, error=f"Operation must be one of {sorted(_MONGO_READ_OPS)}."
        )
    if not query.get("collection"):
        return ValidationResult(ok=False, query=query, error="Missing `collection`.")
    if op == "aggregate":
        pipeline = query.get("pipeline")
        if not isinstance(pipeline, list):
            return ValidationResult(ok=False, query=query, error="`pipeline` must be a list.")
        for stage in pipeline:
            if any(str(k).startswith("$out") or str(k).startswith("$merge") for k in stage):
                return ValidationResult(
                    ok=False, query=query, error="Write stages ($out/$merge) are not allowed."
                )
    return ValidationResult(ok=True, query=query)
