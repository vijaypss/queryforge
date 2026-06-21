"""
Domain-agnostic schema representation.

The whole engine is generic because it never hardcodes a domain. A *schema spec*
(loaded from a YAML file in `config/`) is the only thing that ties the engine to a
particular database — e-commerce, HR, finance, healthcare, or anything else.

Each spec describes tables/collections, their columns/fields, human-readable
descriptions, and a handful of curated natural-language -> query examples. Those
descriptions and examples are what get embedded and retrieved at query time (the
"R" in RAG), so writing good descriptions is how you adapt the system to a new
domain — no code changes required.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Backend = Literal["sql", "nosql"]


class Column(BaseModel):
    """A single column (SQL) or field (NoSQL)."""

    name: str
    type: str = "text"
    description: str = ""
    # Optional FK hint for SQL joins, e.g. "customers.id"
    references: str | None = None
    examples: list[str] = Field(default_factory=list)

    def to_document(self, table: str) -> str:
        """Render this column as a retrievable text chunk."""
        bits = [f"Column `{table}.{self.name}` (type: {self.type})."]
        if self.description:
            bits.append(self.description)
        if self.references:
            bits.append(f"Foreign key to {self.references}.")
        if self.examples:
            bits.append("Example values: " + ", ".join(map(str, self.examples)) + ".")
        return " ".join(bits)


class Table(BaseModel):
    """A table (SQL) or collection (NoSQL)."""

    name: str
    description: str = ""
    columns: list[Column] = Field(default_factory=list)

    def to_document(self) -> str:
        cols = ", ".join(c.name for c in self.columns)
        desc = self.description or ""
        return f"Table `{self.name}`: {desc} Columns: {cols}."

    def ddl(self) -> str:
        """A compact DDL-like signature used inside the LLM prompt."""
        lines = [f"TABLE {self.name} ("]
        for c in self.columns:
            ref = f"  -- FK -> {c.references}" if c.references else ""
            note = f"  -- {c.description}" if c.description else ""
            lines.append(f"    {c.name} {c.type},{ref}{note}".rstrip(","))
        lines.append(")")
        return "\n".join(lines)


class Example(BaseModel):
    """A curated NL -> query pair used for few-shot retrieval."""

    question: str
    query: str
    # Free-form: for SQL this is the dialect; for NoSQL the target collection.
    note: str = ""


class SchemaSpec(BaseModel):
    """Everything the engine needs to know about one database."""

    name: str
    backend: Backend = "sql"
    dialect: str = "sqlite"  # sql dialect, or "mongodb" for nosql
    description: str = ""
    tables: list[Table] = Field(default_factory=list)
    examples: list[Example] = Field(default_factory=list)

    # ----- convenience accessors -------------------------------------------------
    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name == name), None)

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def ddl_for(self, names: list[str]) -> str:
        """Compact schema text for only the given tables (used by the prompt)."""
        chosen = [t for t in self.tables if t.name in names] or self.tables
        return "\n\n".join(t.ddl() for t in chosen)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SchemaSpec":
        data = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(data)


def load_schema(path: str | Path) -> SchemaSpec:
    return SchemaSpec.from_yaml(path)
