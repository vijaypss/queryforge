"""Exercise the LLM-backed code path with a canned model response (EchoLLM)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from queryforge.generators import LLMNoSqlGenerator, LLMSqlGenerator  # noqa: E402
from queryforge.llm import EchoLLM  # noqa: E402
from queryforge.retrieval import Indexer, Retriever  # noqa: E402
from queryforge.embeddings import build_embedder  # noqa: E402
from queryforge.vectorstore import build_vector_store  # noqa: E402
from queryforge.schema import load_schema  # noqa: E402


def _retriever(schema):
    emb = build_embedder("tfidf")
    store = build_vector_store("memory")
    Indexer(emb, store).index(schema)
    return Retriever(emb, store, schema)


def test_llm_sql_path_parses_and_validates():
    schema = load_schema(ROOT / "config/ecommerce.yaml")
    ret = _retriever(schema)
    canned = '{"query": "SELECT name, price FROM products ORDER BY price DESC LIMIT 3", ' \
             '"explanation": "Three priciest products.", "tables": ["products"]}'
    gen = LLMSqlGenerator(EchoLLM(canned))
    ctx = ret.retrieve("most expensive products")
    res = gen.generate("most expensive products", ctx, schema)
    assert res.ok
    assert "products" in res.query.lower()
    assert res.explanation


def test_llm_sql_path_rejects_unsafe_model_output():
    schema = load_schema(ROOT / "config/ecommerce.yaml")
    ret = _retriever(schema)
    canned = '{"query": "DELETE FROM products", "explanation": "oops"}'
    gen = LLMSqlGenerator(EchoLLM(canned))
    ctx = ret.retrieve("remove products")
    res = gen.generate("remove products", ctx, schema)
    assert not res.ok  # validation blocks the unsafe statement


def test_llm_handles_markdown_fenced_json():
    schema = load_schema(ROOT / "config/ecommerce.yaml")
    ret = _retriever(schema)
    canned = '```json\n{"query": "SELECT * FROM customers", "explanation": "all"}\n```'
    gen = LLMSqlGenerator(EchoLLM(canned))
    ctx = ret.retrieve("all customers")
    res = gen.generate("all customers", ctx, schema)
    assert res.ok


def test_llm_nosql_path():
    schema = load_schema(ROOT / "config/content_platform.yaml")
    ret = _retriever(schema)
    canned = '{"query": {"collection": "posts", "operation": "find", ' \
             '"filter": {"status": "published"}}, "explanation": "published posts"}'
    gen = LLMNoSqlGenerator(EchoLLM(canned))
    ctx = ret.retrieve("published posts")
    res = gen.generate("published posts", ctx, schema)
    assert res.ok
    assert res.query["operation"] == "find"
