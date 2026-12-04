"""Construye el índice: documentos → chunks → embeddings → base vectorial.

Uso:  python -m rag.ingest                        (usa VECTOR_STORE del .env; por defecto json)
      python -m rag.ingest --store chroma         (data/chroma/)
      python -m rag.ingest --size 500 --overlap 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agent.config import Settings
from agent.llm import make_client
from rag.chunker import Chunk, chunk_document
from rag.store import make_store

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "docs"


def load_documents(folder: Path = DOCS_DIR) -> list[tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.md")) + sorted(folder.glob("*.txt"))]


def embed_texts(client, deployment: str, texts: list[str], batch: int = 64) -> tuple[list[list[float]], int]:
    out: list[list[float]] = []
    tokens = 0
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=deployment, input=texts[i:i + batch])
        out.extend(d.embedding for d in resp.data)
        tokens += resp.usage.prompt_tokens
    return out, tokens


def build(store_kind: str | None = None, size: int = 900, overlap: int = 150):
    s = Settings.from_env()
    chunks: list[Chunk] = []
    for name, text in load_documents():
        chunks.extend(chunk_document(name, text, size, overlap))
    vectors, tokens = embed_texts(make_client(s), s.embeddings_deployment, [f"{c.title}\n{c.text}" for c in chunks])
    store = make_store(store_kind, reset=True)       # índice nuevo, sin restos de otra configuración
    store.add(chunks, vectors)
    store.save()
    return store, tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", choices=["json", "chroma"], default=None)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--overlap", type=int, default=150)
    a = ap.parse_args()
    store, tokens = build(a.store, a.size, a.overlap)
    print(f"Listo [{type(store).__name__}]: {store.count()} chunks de {len(load_documents())} documentos "
          f"(size={a.size}, overlap={a.overlap}) · {tokens} tokens · US$ {tokens * 0.02 / 1e6:.6f}")


if __name__ == "__main__":
    main()
