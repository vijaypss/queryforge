"""QueryForge — generic natural-language -> SQL & NoSQL via RAG."""
from .engine import QueryForge, QueryForgeResult
from .schema import SchemaSpec, load_schema
from .config import Settings

__version__ = "0.1.0"
__all__ = ["QueryForge", "QueryForgeResult", "SchemaSpec", "load_schema", "Settings"]
