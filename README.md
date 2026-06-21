# QueryForge

**Ask your database a question in plain English. Get back a validated SQL or MongoDB query — and its results.**

QueryForge is a generic, domain-agnostic natural-language-to-query engine built on a Retrieval-Augmented Generation (RAG) pipeline. Point it at *any* business domain — e-commerce, HR, content, finance, logistics — by writing a single schema file. No code changes, no retraining.

```
"show the 3 most expensive products"
        │
        ▼
QueryForge  ──►  SELECT * FROM products ORDER BY price DESC LIMIT 3
        │
        ▼
   ┌─────────┬──────────┬─────────┐
   │ Laptop  │ Monitor  │ Desk    │   ← live results from your DB
   └─────────┴──────────┴─────────┘
```

The whole thing **runs offline out of the box** — no API key, no model download, no database server — so it's trivial to demo. Swap in Claude or OpenAI, real semantic embeddings, and a persistent vector store with environment variables when you want production behavior.

---

## Why RAG? (the core idea)

The naive way to do text-to-SQL is to paste the entire database schema into the prompt and ask the model to write a query. That breaks the moment the schema is real: a database with hundreds of tables and thousands of columns blows past the context window, buries the relevant tables in noise, and costs a fortune per call.

QueryForge treats the schema as a **knowledge base** and retrieves only what each question needs:

- Every table, column, and curated example is embedded and indexed once.
- At query time, the user's question retrieves the *top-k most relevant* tables and columns, plus the closest few-shot examples.
- Foreign-key targets of retrieved tables are pulled in automatically, so joins still work.
- Only that focused slice of schema is injected into the prompt.

This is what makes the approach scale to large, messy, real-world databases — and it's the part worth talking about in an interview.

---

## Architecture

```
                    ┌──────────────────────────────────────────────┐
                    │                  INDEX (once)                  │
   schema.yaml ───► │  tables + columns + examples → Embedder        │
                    │                 → Vector Store                 │
                    └──────────────────────────────────────────────┘

   "top 3 highest paid employees"
        │
        ▼
   ┌──────────┐   relevant     ┌───────────┐   prompt     ┌──────────┐
   │ Retriever│ ─ tables/cols ─►│ Generator │ ───────────►│   LLM    │
   │  (RAG)   │   + examples    │           │◄─── JSON ────│ (or rule)│
   └──────────┘                 └─────┬─────┘              └──────────┘
                                      │ {query, explanation, tables}
                                      ▼
                                ┌───────────┐  reject writes / DROP / $out
                                │ Validator │  (read-only, dialect-aware)
                                └─────┬─────┘
                                      │ safe query
                                      ▼
                                ┌───────────┐
                                │ Executor  │  SQLite  /  MongoDB
                                └─────┬─────┘
                                      │ rows
                                      ▼
                                  results + query + explanation
```

**Pipeline:** `retrieve → generate → validate → execute`, with an optional one-shot **auto-repair** step that feeds an execution error back to the LLM to fix its own query.

Every stage is a swappable component behind a small interface:

| Stage | Offline default | Production option | Env var |
|---|---|---|---|
| Embeddings | TF-IDF (scikit-learn) | Sentence-Transformers | `QF_EMBEDDER` |
| Vector store | In-memory NumPy cosine | ChromaDB | `QF_VECTOR_STORE` |
| Generator | Rule-based heuristic | Claude / OpenAI | `QF_LLM_PROVIDER` |
| Executor | SQLite / mongomock | SQLite / real MongoDB | (by schema) |

---

## Quickstart (offline, ~30 seconds)

```bash
pip install -r requirements.txt
python scripts/seed.py        # build the demo SQLite databases
make ui                       # or: streamlit run app/streamlit_app.py
```

Or drive it from Python:

```python
from queryforge import QueryForge

qf = QueryForge.from_yaml("config/ecommerce.yaml").attach_sqlite("data/db/ecommerce.db")

result = qf.ask("show the 3 most expensive products")
print(result.generation.query)    # SELECT * FROM products ORDER BY price DESC LIMIT 3
print(result.execution.rows)      # [{'name': 'Laptop', 'price': 1299.0, ...}, ...]
print(result.retrieved_tables)    # ['products', 'categories', ...]  ← what RAG pulled in

# Or get a flat, JSON-ready dict for an API response:
result.to_dict()                  # {'query': ..., 'explanation': ..., 'result': {...}}
```

NoSQL works the same way — the schema's `backend: nosql` flag is the only difference:

```python
from queryforge import QueryForge
from scripts.seed import content_platform_documents

qf = QueryForge.from_yaml("config/content_platform.yaml").attach_mongo()
for collection, docs in content_platform_documents().items():
    qf.executor.load_documents(collection, docs)   # demo data into mongomock

result = qf.ask("how many posts are there")
print(result.generation.query)    # {'collection': 'posts', 'operation': 'count', 'filter': {}}
print(result.execution.rows)      # [{'count': 5}]
```

---

## Going to production

Everything is controlled by environment variables — copy `.env.example` to `.env`:

```bash
pip install -r requirements-prod.txt

export QF_LLM_PROVIDER=anthropic
export QF_LLM_MODEL=claude-opus-4-8
export ANTHROPIC_API_KEY=sk-ant-...
export QF_EMBEDDER=sbert          # real semantic retrieval
export QF_VECTOR_STORE=chroma     # persistent index
```

No code changes. The same `qf.ask(...)` call now routes through Claude for generation, Sentence-Transformers for retrieval, and Chroma for storage.

---

## Adding a new domain (this is the genericity story)

QueryForge has zero domain logic baked in. To support a new domain you write **one YAML file** — no Python:

```yaml
name: logistics
backend: sql          # or: nosql
dialect: sqlite

tables:
  - name: shipments
    description: One row per package shipment, with status and cost.
    columns:
      - { name: id,        type: INTEGER, pk: true }
      - { name: carrier,   type: TEXT,    description: Shipping company name }
      - { name: cost,      type: REAL,    description: Shipping cost in USD }
      - { name: status,    type: TEXT,    description: delivered, in_transit, pending }

examples:
  - question: how many shipments are delivered
    query: SELECT COUNT(*) FROM shipments WHERE status = 'delivered'
```

Good **column descriptions** and a handful of **examples** are what make retrieval and generation accurate — that's where the domain knowledge lives, in data rather than code. Three reference schemas ship in `config/`: `ecommerce.yaml` and `hr.yaml` (SQL), `content_platform.yaml` (NoSQL).

---

## Safety: read-only by construction

Generated queries are parsed and validated *before* they ever touch a database:

- **SQL** (via `sqlglot`): only `SELECT` / `WITH` / `UNION` / subqueries are allowed. Any `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, or `TRUNCATE` — even hidden inside a CTE — is rejected. The validated query is transpiled to the target dialect.
- **NoSQL**: only read operations (`find`, `aggregate`, `count`, `distinct`) pass. Write stages like `$out` and `$merge` are blocked.

A malformed or unsafe query never reaches your data.

---

## REST API

```bash
make api      # uvicorn queryforge.api:app --app-dir src
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{
  "schema_name": "ecommerce",
  "question": "how many customers are there?",
  "execute": true
}'
```

```json
{
  "question": "how many customers are there?",
  "backend": "sql",
  "ok": true,
  "query": "SELECT COUNT(*) AS total FROM customers",
  "explanation": "Counts all rows in customers.",
  "strategy": "heuristic",
  "retrieved_tables": ["customers", "products", "categories", "orders", "order_items"],
  "result": { "ok": true, "columns": ["total"], "rows": [{ "total": 4 }], "row_count": 1 }
}
```

Endpoints: `GET /health`, `GET /schemas`, `POST /ask`.

---

## Evaluation

A small benchmark (`eval/testset.jsonl`) checks two things per question: did the query **execute to the right answer**, and did RAG **retrieve the right tables**.

```bash
make eval     # python eval/benchmark.py
```

Offline path (`heuristic` generator + `tfidf` embedder):

| Domain | Execution accuracy | Table-retrieval recall |
|---|---|---|
| ecommerce | 5/5 | 5/5 |
| hr | 4/4 | 4/4 |
| content_platform | 3/3 | 3/3 |
| **Overall** | **12/12 (100%)** | **12/12 (100%)** |

Run the same benchmark against Claude with `QF_LLM_PROVIDER=anthropic make eval` to measure the LLM path.

---

## Project layout

```
queryforge/
├── src/queryforge/
│   ├── schema.py        # YAML → pydantic schema models (DDL, documents)
│   ├── embeddings.py    # TF-IDF (default) / Sentence-Transformers
│   ├── vectorstore.py   # in-memory cosine (default) / Chroma
│   ├── retrieval.py     # Indexer + Retriever  ← the RAG core
│   ├── prompts.py       # system/user prompts + tolerant JSON parsing
│   ├── llm.py           # Echo (test) / Anthropic / OpenAI clients
│   ├── generators.py    # LLM + heuristic SQL/NoSQL generators
│   ├── validation.py    # read-only enforcement (sqlglot + mongo)
│   ├── execution.py     # SQLite / MongoDB executors
│   ├── engine.py        # QueryForge orchestrator (the public API)
│   ├── api.py           # FastAPI service
│   └── config.py        # env-driven Settings
├── config/              # domain schema specs (the only thing you edit)
├── scripts/seed.py      # build demo databases
├── app/streamlit_app.py # demo UI
├── eval/                # benchmark + test set
└── tests/               # 20 tests: engine, validation, LLM path
```

---

## Tech stack

Python 3.10+ · scikit-learn · NumPy · sqlglot · pydantic · FastAPI · Streamlit · pytest · mongomock — with optional Sentence-Transformers, ChromaDB, Anthropic, OpenAI, and PyMongo for production.

---

## Tests

```bash
pip install -r requirements.txt
pytest -q     # 20 passed
```

## License

Released under the [MIT License](LICENSE) — free to use, modify, and distribute with attribution.
