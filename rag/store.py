"""Puerto VectorStore y su adaptador JSON.

El agente solo habla con el puerto (add / search / count). Cambiar a Chroma o a
Azure AI Search es escribir otro adaptador con los mismos tres métodos.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from rag.chunker import Chunk


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def search(self, vector: list[float], k: int = 4) -> list[tuple[Chunk, float]]: ...
    def save(self) -> None: ...
    def count(self) -> int: ...


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class JsonStore:
    """Índice en un archivo JSON. Suficiente para decenas o cientos de chunks."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._items: dict[str, tuple[Chunk, list[float]]] = {}
        if self.path.exists():
            for row in json.loads(self.path.read_text(encoding="utf-8")):
                emb = row.pop("embedding")
                self._items[row["id"]] = (Chunk(**row), emb)

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for c, e in zip(chunks, embeddings):
            self._items[c.id] = (c, e)          # upsert: el mismo id reemplaza

    def search(self, vector: list[float], k: int = 4, source: str | None = None) -> list[tuple[Chunk, float]]:
        scored = [(c, cosine(vector, e)) for c, e in self._items.values() if source in (None, c.source)]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._items)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{**asdict(c), "embedding": [round(x, 6) for x in e]} for c, e in self._items.values()]
        self.path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def make_store(kind: str | None = None, reset: bool = False):
    """Elige el adaptador con VECTOR_STORE (json | chroma). Cambiar de base es configuración."""
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data"
    kind = (kind or os.getenv("VECTOR_STORE") or "json").lower()
    if kind == "chroma":
        from rag.chroma_store import ChromaStore
        return ChromaStore(os.getenv("CHROMA_PATH", root / "chroma"), reset=reset)
    if kind == "json":
        path = Path(os.getenv("INDEX_PATH", root / "index.json"))
        if reset and path.exists():
            path.unlink()
        return JsonStore(path)
    raise ValueError(f"VECTOR_STORE desconocido: {kind!r} (usa json o chroma)")
