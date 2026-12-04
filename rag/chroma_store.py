"""Adaptador Chroma del puerto VectorStore (R3). El agente no se entera del cambio.

Persiste en data/chroma/ (viaja dentro de la imagen). Distancia coseno → score = 1 − distancia.
"""
from __future__ import annotations

from pathlib import Path

from rag.chunker import Chunk

COLLECTION = "fup"


class ChromaStore:
    def __init__(self, path: str | Path, reset: bool = False):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.client = chromadb.PersistentClient(path=str(path),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        if reset:
            try:
                self.client.delete_collection(COLLECTION)
            except Exception:  # noqa: BLE001 - no existía
                pass
        self.col = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.col.upsert(ids=[c.id for c in chunks], embeddings=embeddings,
                        documents=[c.text for c in chunks],
                        metadatas=[{"source": c.source, "title": c.title} for c in chunks])

    def count(self) -> int:
        return self.col.count()

    def search(self, vector: list[float], k: int = 4, source: str | None = None) -> list[tuple[Chunk, float]]:
        n = self.count()
        if n == 0:
            return []
        res = self.col.query(query_embeddings=[vector], n_results=min(k, n),
                             where={"source": source} if source else None)
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append((Chunk(id=cid, source=meta["source"], title=meta.get("title", ""), text=doc), 1 - dist))
        return out

    def save(self) -> None:          # Chroma ya persiste solo
        pass
