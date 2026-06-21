"""
Evaluation harness.

Reports two standard text-to-query metrics over eval/testset.jsonl:

  * Execution accuracy — does the generated query run and return the expected
    result (row count, scalar value, and/or sort order)?
  * Table-retrieval recall — did the RAG retriever surface the table(s) the
    question actually needs?

Run:  python eval/benchmark.py                # offline heuristic
      QF_LLM_PROVIDER=anthropic python eval/benchmark.py   # with Claude
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from queryforge import QueryForge  # noqa: E402
from queryforge.config import Settings  # noqa: E402
from scripts.seed import (  # noqa: E402
    content_platform_documents,
    seed_ecommerce,
    seed_hr,
)

TESTSET = ROOT / "eval" / "testset.jsonl"


def build_engines(settings: Settings) -> dict[str, QueryForge]:
    db_dir = ROOT / "data" / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    seed_ecommerce(db_dir / "ecommerce.db")
    seed_hr(db_dir / "hr.db")

    engines = {}
    for name in ("ecommerce", "hr"):
        engines[name] = QueryForge.from_yaml(
            ROOT / f"config/{name}.yaml", settings=settings
        ).attach_sqlite(str(db_dir / f"{name}.db"))

    cp = QueryForge.from_yaml(ROOT / "config/content_platform.yaml", settings=settings)
    cp.attach_mongo()
    for coll, docs in content_platform_documents().items():
        cp.executor.load_documents(coll, docs)
    engines["content_platform"] = cp
    return engines


def check_execution(case: dict, result) -> bool:
    ex = result.execution
    if ex is None or not ex.ok:
        return False
    if "expect_rowcount" in case and ex.row_count != case["expect_rowcount"]:
        return False
    if "expect_value" in case:
        col, val = case["expect_value"]["column"], case["expect_value"]["value"]
        if not ex.rows or ex.rows[0].get(col) != val:
            return False
    if "expect_order_desc" in case:
        col = case["expect_order_desc"]
        vals = [r[col] for r in ex.rows if col in r]
        if vals != sorted(vals, reverse=True):
            return False
    if "expect_order_asc" in case:
        col = case["expect_order_asc"]
        vals = [r[col] for r in ex.rows if col in r]
        if vals != sorted(vals):
            return False
    return True


def main() -> None:
    settings = Settings.load()
    engines = build_engines(settings)
    cases = [json.loads(line) for line in TESTSET.read_text().splitlines() if line.strip()]

    totals = defaultdict(lambda: [0, 0])  # schema -> [passed, count]
    retrieval_hits = 0
    exec_hits = 0

    print(f"Provider: {settings.llm_provider} | Embedder: {settings.embedder}\n")
    print(f"{'schema':<18}{'exec':<6}{'tables':<8}question")
    print("-" * 70)
    for case in cases:
        engine = engines[case["schema"]]
        result = engine.ask(case["question"])

        retrieved = set(result.retrieved_tables or [])
        need = set(case.get("expect_tables", []))
        tables_ok = need.issubset(retrieved)
        exec_ok = check_execution(case, result)

        retrieval_hits += int(tables_ok)
        exec_hits += int(exec_ok)
        totals[case["schema"]][0] += int(exec_ok)
        totals[case["schema"]][1] += 1

        print(f"{case['schema']:<18}{'✓' if exec_ok else '✗':<6}"
              f"{'✓' if tables_ok else '✗':<8}{case['question']}")

    n = len(cases)
    print("-" * 70)
    print(f"Execution accuracy:      {exec_hits}/{n} = {exec_hits / n:.0%}")
    print(f"Table-retrieval recall:  {retrieval_hits}/{n} = {retrieval_hits / n:.0%}")
    print("\nBy domain:")
    for schema, (passed, count) in totals.items():
        print(f"  {schema:<18}{passed}/{count} = {passed / count:.0%}")


if __name__ == "__main__":
    main()
