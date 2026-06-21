"""Validation / safety tests — the layer that keeps generated queries read-only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from queryforge.validation import validate_mongo, validate_sql  # noqa: E402


def test_select_is_allowed():
    assert validate_sql("SELECT * FROM customers").ok


def test_insert_is_rejected():
    res = validate_sql("INSERT INTO customers (name) VALUES ('x')")
    assert not res.ok
    assert "read-only" in res.error.lower() or "select" in res.error.lower()


def test_delete_is_rejected():
    assert not validate_sql("DELETE FROM customers").ok


def test_drop_is_rejected():
    assert not validate_sql("DROP TABLE customers").ok


def test_update_inside_cte_is_rejected():
    # ensure we walk the whole tree, not just the root
    sql = "WITH x AS (SELECT 1) DELETE FROM customers"
    assert not validate_sql(sql).ok


def test_syntax_error_is_caught():
    res = validate_sql("SELEC * FRM customers")
    assert not res.ok


def test_dialect_transpile():
    # LIMIT/OFFSET style should transpile cleanly to sqlite
    res = validate_sql("SELECT name FROM products ORDER BY price DESC LIMIT 5", dialect="sqlite")
    assert res.ok
    assert "limit" in res.query.lower()


def test_mongo_find_ok():
    assert validate_mongo({"collection": "posts", "operation": "find", "filter": {}}).ok


def test_mongo_missing_collection():
    assert not validate_mongo({"operation": "find", "filter": {}}).ok


def test_mongo_write_stage_rejected():
    q = {"collection": "posts", "operation": "aggregate",
         "pipeline": [{"$out": "dump"}]}
    assert not validate_mongo(q).ok
