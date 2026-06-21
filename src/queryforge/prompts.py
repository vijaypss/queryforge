"""
Prompt construction.

These functions assemble the retrieved context (focused schema + similar examples)
into a prompt. The model is asked to return strict JSON so we can parse the query
and a short explanation without brittle string scraping.
"""
from __future__ import annotations

import json

from .retrieval import RetrievedContext
from .schema import SchemaSpec

_JSON_CONTRACT = (
    'Respond with ONLY a JSON object, no markdown fences, of the form:\n'
    '{"query": "<the query>", "explanation": "<one sentence>", '
    '"tables": ["<tables/collections used>"]}'
)


def sql_system_prompt(dialect: str) -> str:
    return (
        f"You are an expert data analyst who writes correct, safe {dialect} SQL.\n"
        "Rules:\n"
        "- Use ONLY the tables and columns provided in the schema.\n"
        "- Produce a single read-only SELECT statement. Never write INSERT/UPDATE/"
        "DELETE/DROP/ALTER.\n"
        "- Prefer explicit JOINs using the foreign keys shown.\n"
        "- If the question is ambiguous, make a reasonable assumption and state it "
        "in the explanation.\n"
        f"{_JSON_CONTRACT}"
    )


def nosql_system_prompt() -> str:
    return (
        "You are an expert who writes MongoDB queries.\n"
        "Rules:\n"
        "- Use ONLY the collections and fields provided in the schema.\n"
        "- Return the query as a JSON object with keys: `collection` (string), "
        "`operation` (\"find\" or \"aggregate\"), and either `filter`+`projection` "
        "(for find) or `pipeline` (a list, for aggregate).\n"
        "- Read-only operations only.\n"
        'Respond with ONLY a JSON object of the form:\n'
        '{"query": {<mongo query object>}, "explanation": "<one sentence>", '
        '"tables": ["<collection used>"]}'
    )


def _examples_block(context: RetrievedContext) -> str:
    if not context.examples:
        return ""
    lines = ["Here are similar examples for reference:"]
    for q, query in context.examples:
        lines.append(f"Q: {q}\nA: {query}")
    return "\n".join(lines)


def build_user_prompt(question: str, context: RetrievedContext, schema: SchemaSpec) -> str:
    ddl = schema.ddl_for(context.tables)
    parts = [
        f"Database: {schema.name} — {schema.description}",
        "Relevant schema:",
        ddl,
    ]
    extra_cols = [c for c in context.column_docs]
    if extra_cols:
        parts.append("Column notes:\n" + "\n".join(f"- {c}" for c in extra_cols))
    examples = _examples_block(context)
    if examples:
        parts.append(examples)
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def parse_llm_json(raw: str) -> dict:
    """Tolerant JSON parse: strips markdown fences and trailing prose."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    # Grab the outermost JSON object.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        # An unterminated string almost always means the response was cut off at
        # the token limit. Surface that hint instead of a raw parser error.
        if start != -1 and (end == -1 or "nterminated" in str(exc)):
            raise ValueError(
                "model output looks truncated (likely hit the token limit) — "
                "raise QF_LLM_MAX_TOKENS or use a lighter model"
            ) from exc
        raise
