"""Observabilidad (S8): costo por petición, versión del prompt, redacción y métricas.

Por defecto NO se guarda lo que escribió la persona: se guarda qué versión de prompt respondió.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import threading

# US$ por 1M de tokens: gpt-5.4-mini (GlobalStandard) y text-embedding-3-small. Se cambian en .env.
DEFAULT_PRICES = {"PRICE_INPUT_PER_1M": 0.75, "PRICE_OUTPUT_PER_1M": 4.50, "PRICE_EMBEDDINGS_PER_1M": 0.02}


def _price(name: str) -> float:
    try:
        return float(os.getenv(name) or DEFAULT_PRICES[name])
    except ValueError:
        return DEFAULT_PRICES[name]


def costo(prompt_tokens: int, completion_tokens: int, embedding_tokens: int = 0) -> float:
    return round((prompt_tokens * _price("PRICE_INPUT_PER_1M") + completion_tokens * _price("PRICE_OUTPUT_PER_1M")
                  + embedding_tokens * _price("PRICE_EMBEDDINGS_PER_1M")) / 1_000_000, 6)


def prompt_version(system_prompt: str) -> str:
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:8]


def redactar(texto: str, limite: int = 200) -> str:
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[correo]", texto)
    t = re.sub(r"\d{4,}", "[número]", t)
    return t[:limite]


def percentil(valores: list[float], p: float) -> float:
    if not valores:
        return 0.0
    v = sorted(valores)
    i = max(0, math.ceil(p / 100 * len(v)) - 1)
    return v[i]


class Metricas:
    """Acumula por proceso (se reinicia con la réplica). Suficiente para la demo y /metrics."""

    def __init__(self):
        self._lock = threading.Lock()
        self.costos: list[float] = []
        self.ms: list[float] = []
        self.versiones: dict[str, int] = {}

    def registrar(self, costo_usd: float, ms: float, version: str) -> None:
        with self._lock:
            self.costos.append(costo_usd)
            self.ms.append(ms)
            self.versiones[version] = self.versiones.get(version, 0) + 1

    def resumen(self) -> dict:
        with self._lock:
            return {"peticiones": len(self.costos),
                    "costo_total_usd": round(sum(self.costos), 6),
                    "costo_p50_usd": percentil(self.costos, 50),
                    "costo_p95_usd": percentil(self.costos, 95),
                    "ms_p50": percentil(self.ms, 50),
                    "ms_p95": percentil(self.ms, 95),
                    "prompt_versions": dict(self.versiones)}
