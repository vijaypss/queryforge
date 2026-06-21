"""
QueryForge — Streamlit demo.

Run:  streamlit run app/streamlit_app.py

Pick a business domain, type a question in plain English, and watch the full RAG
pipeline: retrieved tables -> generated query -> live results. Works offline in
"heuristic" mode; switch the provider in the sidebar to use Claude/OpenAI.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from queryforge.config import Settings  # noqa: E402
from queryforge.engine import QueryForge  # noqa: E402
from queryforge.schema import load_schema  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DB_DIR = Path(os.getenv("QF_SQLITE_DIR", str(Path(__file__).resolve().parents[1] / "data/db")))

st.set_page_config(page_title="QueryForge", page_icon="⚒️", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background: #0e1117; }
      .qf-pill { display:inline-block; background:#1f2630; color:#7dd3fc;
                 border:1px solid #334155; border-radius:999px; padding:2px 10px;
                 margin:2px; font-size:12px; }
      .qf-title { font-size:34px; font-weight:800; letter-spacing:-1px; }
      .qf-sub { color:#94a3b8; margin-top:-8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Indexing schemas…")
def build_registry(provider: str, model: str) -> dict[str, QueryForge]:
    settings = Settings(llm_provider=provider, llm_model=model)
    engines: dict[str, QueryForge] = {}
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        schema = load_schema(path)
        engine = QueryForge(schema, settings=settings)
        if schema.backend == "sql":
            db = DB_DIR / f"{schema.name}.db"
            if db.exists():
                engine.attach_sqlite(str(db))
        else:
            engine.attach_mongo()
            try:
                from scripts.seed import content_platform_documents
                for coll, docs in content_platform_documents().items():
                    engine.executor.load_documents(coll, docs)
            except Exception:
                pass
        engines[schema.name] = engine
    return engines


# ---------------------------------------------------------------- sidebar
st.sidebar.header("⚙️ Settings")
provider = st.sidebar.selectbox(
    "LLM provider",
    ["heuristic", "anthropic", "openai", "gemini", "groq"],
    help="`heuristic` runs fully offline. The others need an API key in the environment.",
)
_default_model = {
    "anthropic": "claude-opus-4-8",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
}.get(provider, "gpt-4o-mini")
model = st.sidebar.text_input("Model", value=_default_model)
if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
    st.sidebar.warning("Set ANTHROPIC_API_KEY to use Claude.")
if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
    st.sidebar.warning("Set OPENAI_API_KEY to use OpenAI.")
if provider == "gemini" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    st.sidebar.warning("Set GEMINI_API_KEY to use Gemini.")
if provider == "groq" and not os.getenv("GROQ_API_KEY"):
    st.sidebar.warning("Set GROQ_API_KEY to use Groq.")

registry = build_registry(provider, model)

# ---------------------------------------------------------------- header
st.markdown('<div class="qf-title">⚒️ QueryForge</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="qf-sub">Natural language → SQL &amp; NoSQL, powered by retrieval-augmented generation.</div>',
    unsafe_allow_html=True,
)
st.write("")

domain = st.selectbox("Business domain", list(registry.keys()))
engine = registry[domain]
schema = engine.schema

with st.expander(f"Schema · {schema.backend.upper()} ({schema.dialect})", expanded=False):
    st.caption(schema.description.strip())
    for t in schema.tables:
        cols = ", ".join(c.name for c in t.columns)
        st.markdown(f"**{t.name}** — {cols}")

# Example chips
st.caption("Try one of these:")
examples = [e.question for e in schema.examples] or ["How many records are there?"]
chip_cols = st.columns(min(len(examples), 3))
if "question" not in st.session_state:
    st.session_state.question = examples[0]
for i, ex in enumerate(examples[:6]):
    if chip_cols[i % len(chip_cols)].button(ex, key=f"ex{i}"):
        st.session_state.question = ex

question = st.text_input("Ask a question", key="question")

if st.button("Generate query ▶", type="primary") or question:
    with st.spinner("Thinking…"):
        result = engine.ask(question)
    gen = result.generation

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Generated query")
        if result.backend == "sql":
            st.code(gen.query if gen.ok else (gen.error or ""), language="sql")
        else:
            st.json(gen.query if gen.ok else {"error": gen.error})
        if gen.explanation:
            st.caption(gen.explanation)
        st.markdown(
            "Retrieved tables: "
            + " ".join(f'<span class="qf-pill">{t}</span>' for t in (result.retrieved_tables or [])),
            unsafe_allow_html=True,
        )
        st.caption(f"strategy: {gen.strategy}")

    with right:
        st.subheader("Results")
        if result.execution and result.execution.ok:
            df = pd.DataFrame(result.execution.rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"{result.execution.row_count} row(s)")
        elif result.execution:
            st.error(result.execution.error)
        elif not gen.ok:
            st.error(gen.error)
        else:
            st.info("No database attached for this schema.")

st.divider()
st.caption("QueryForge · RAG retrieves only the relevant schema, so it scales to large databases.")
