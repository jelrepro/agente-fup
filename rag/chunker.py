"""Chunking: parte cada documento en pedazos de tamaño justo, con solapamiento.

Corta por párrafos (no a mitad de idea) y junta párrafos hasta `size` caracteres.
El solapamiento repite el final del chunk anterior para no perder contexto en el borde.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    id: str        # p. ej. "03_evaluacion_y_notas.md#2"
    source: str    # nombre del archivo: es lo que se cita
    title: str     # primer título del documento
    text: str


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if current and len(current) + len(p) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and " " in tail:                      # el solapamiento empieza en una palabra completa
                tail = tail[tail.index(" ") + 1:]
            current = (tail + "\n\n" + p) if tail else p
        else:
            current = (current + "\n\n" + p) if current else p
    if current:
        chunks.append(current)
    return chunks


def chunk_document(source: str, text: str, size: int = 900, overlap: int = 150) -> list[Chunk]:
    title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), source)
    return [Chunk(id=f"{source}#{i}", source=source, title=title, text=t)
            for i, t in enumerate(split_text(text, size, overlap))]
