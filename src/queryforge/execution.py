"""
Execution.

Runs a *validated* query against a real engine and returns rows. SQL uses the
stdlib ``sqlite3`` (zero dependencies). NoSQL uses ``mongomock`` by default so the
demo runs without a Mongo server; point it at a real ``pymongo`` client for
production. Execution is optional — the engine can also just return the generated
query without running it.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExecutionResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    error: str | None = None


class SqliteExecutor:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def execute(self, sql: str, max_rows: int = 200) -> ExecutionResult:
        try:
            con = sqlite3.connect(self.db_path)
            con.row_factory = sqlite3.Row
            cur = con.execute(sql)
            fetched = cur.fetchmany(max_rows)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = [dict(r) for r in fetched]
            con.close()
            return ExecutionResult(ok=True, columns=cols, rows=rows, row_count=len(rows))
        except Exception as exc:
            return ExecutionResult(ok=False, error=str(exc))


class MongoExecutor:
    def __init__(self, client=None, db_name: str = "queryforge"):
        if client is None:
            import mongomock
            client = mongomock.MongoClient()
        self.db = client[db_name]

    def load_documents(self, collection: str, documents: list[dict]) -> None:
        if documents:
            self.db[collection].insert_many(documents)

    def execute(self, query: dict, max_rows: int = 200) -> ExecutionResult:
        try:
            coll = self.db[query["collection"]]
            op = query["operation"]
            if op == "find":
                cursor = coll.find(query.get("filter", {}), query.get("projection"))
                if query.get("limit"):
                    cursor = cursor.limit(int(query["limit"]))
                rows = [self._clean(d) for d in list(cursor)[:max_rows]]
            elif op == "count":
                n = coll.count_documents(query.get("filter", {}))
                rows = [{"count": n}]
            elif op == "distinct":
                vals = coll.distinct(query["field"], query.get("filter", {}))
                rows = [{query["field"]: v} for v in vals[:max_rows]]
            elif op == "aggregate":
                rows = [self._clean(d) for d in list(coll.aggregate(query["pipeline"]))[:max_rows]]
            else:
                return ExecutionResult(ok=False, error=f"Unsupported operation: {op}")
            cols = list(rows[0].keys()) if rows else []
            return ExecutionResult(ok=True, columns=cols, rows=rows, row_count=len(rows))
        except Exception as exc:
            return ExecutionResult(ok=False, error=str(exc))

    @staticmethod
    def _clean(doc: dict) -> dict:
        doc = dict(doc)
        doc.pop("_id", None)  # ObjectId isn't JSON-serializable; drop it for display
        return doc
