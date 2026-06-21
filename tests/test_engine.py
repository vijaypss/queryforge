"""End-to-end engine tests using the offline heuristic path."""
import os
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from queryforge import QueryForge  # noqa: E402
from queryforge.config import Settings  # noqa: E402
from scripts.seed import seed_ecommerce, seed_hr, content_platform_documents  # noqa: E402


@pytest.fixture(scope="module")
def ecommerce_db(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "ecommerce.db"
    seed_ecommerce(db)
    return str(db)


@pytest.fixture(scope="module")
def hr_db(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "hr.db"
    seed_hr(db)
    return str(db)


def test_count_question(ecommerce_db):
    qf = QueryForge.from_yaml(ROOT / "config/ecommerce.yaml").attach_sqlite(ecommerce_db)
    r = qf.ask("how many customers are there?")
    assert r.generation.ok
    assert "count(*)" in r.generation.query.lower()
    assert r.execution.ok
    assert r.execution.rows[0]["total"] == 4


def test_retrieval_selects_relevant_table(ecommerce_db):
    qf = QueryForge.from_yaml(ROOT / "config/ecommerce.yaml").attach_sqlite(ecommerce_db)
    r = qf.ask("show the most expensive products")
    # products should be retrieved and used
    assert "products" in r.retrieved_tables
    assert "products" in r.generation.query.lower()
    assert "price" in r.generation.query.lower()


def test_top_n_ordering(hr_db):
    qf = QueryForge.from_yaml(ROOT / "config/hr.yaml").attach_sqlite(hr_db)
    r = qf.ask("top 3 highest paid employees")
    assert "salary" in r.generation.query.lower()
    assert "limit 3" in r.generation.query.lower()
    assert r.execution.row_count == 3
    # ordered descending by salary
    salaries = [row["salary"] for row in r.execution.rows]
    assert salaries == sorted(salaries, reverse=True)


def test_nosql_count():
    qf = QueryForge.from_yaml(ROOT / "config/content_platform.yaml")
    qf.attach_mongo()
    for coll, docs in content_platform_documents().items():
        qf.executor.load_documents(coll, docs)
    r = qf.ask("how many posts are there")
    assert r.generation.query["operation"] == "count"
    assert r.execution.rows[0]["count"] == 5


def test_nosql_find():
    qf = QueryForge.from_yaml(ROOT / "config/content_platform.yaml")
    qf.attach_mongo()
    for coll, docs in content_platform_documents().items():
        qf.executor.load_documents(coll, docs)
    r = qf.ask("show all authors")
    assert r.generation.query["collection"] == "authors"
    assert r.execution.row_count == 3


def test_works_without_executor():
    qf = QueryForge.from_yaml(ROOT / "config/ecommerce.yaml")
    r = qf.ask("how many orders", execute=True)  # no executor attached
    assert r.generation.ok
    assert r.execution is None  # generated but not executed
