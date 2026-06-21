"""
FastAPI service.

Exposes the engine over HTTP. A small registry loads every schema in `config/`,
wires up the right executor (SQLite for SQL schemas, an in-process Mongo for NoSQL),
and serves them all from one process.

Run:  uvicorn queryforge.api:app --reload
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import Settings
from .engine import QueryForge
from .schema import load_schema

CONFIG_DIR = Path("config")


class Registry:
    """Loads and holds one QueryForge engine per schema file."""

    def __init__(self, config_dir: Path, settings: Settings):
        self.engines: dict[str, QueryForge] = {}
        self.settings = settings
        for path in sorted(config_dir.glob("*.yaml")):
            self._register(path)

    def _register(self, path: Path) -> None:
        schema = load_schema(path)
        engine = QueryForge(schema, settings=self.settings)
        if schema.backend == "sql":
            db = Path(self.settings.sqlite_dir) / f"{schema.name}.db"
            if db.exists():
                engine.attach_sqlite(str(db))
        else:
            engine.attach_mongo()
            self._seed_mongo(schema.name, engine)
        self.engines[schema.name] = engine

    @staticmethod
    def _seed_mongo(name: str, engine: QueryForge) -> None:
        try:
            from scripts.seed import content_platform_documents
        except Exception:
            return
        if name == "content_platform":
            for coll, docs in content_platform_documents().items():
                engine.executor.load_documents(coll, docs)

    def get(self, name: str) -> QueryForge:
        if name not in self.engines:
            raise HTTPException(404, f"Unknown schema '{name}'. Available: {list(self.engines)}")
        return self.engines[name]


settings = Settings.load()
registry = Registry(CONFIG_DIR, settings)
app = FastAPI(title="QueryForge", version="0.1.0",
              description="Natural language -> SQL & NoSQL via RAG")


class AskRequest(BaseModel):
    schema_name: str
    question: str
    execute: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": settings.llm_provider, "embedder": settings.embedder}


@app.get("/schemas")
def schemas() -> dict:
    return {
        name: {
            "backend": e.schema.backend,
            "dialect": e.schema.dialect,
            "description": e.schema.description.strip(),
            "tables": e.schema.table_names(),
            "executable": e.executor is not None,
        }
        for name, e in registry.engines.items()
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    engine = registry.get(req.schema_name)
    result = engine.ask(req.question, execute=req.execute)
    return result.to_dict()
