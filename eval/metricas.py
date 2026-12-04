"""Métricas deterministas (S6): misma entrada, mismo número.

hit_at_k             ¿la fuente esperada está entre los k recuperados?            → mide la BÚSQUEDA
cita_valida          ¿hay al menos una [n] y todas están entre 1 y n_fuentes?     → mide la GENERACIÓN
abstencion_correcta  sin fuente esperada → se abstiene; con fuente → no se abstiene → mide la HONESTIDAD
"""
from __future__ import annotations

import re

NO_SE = "No lo encuentro en los documentos."


def hit_at_k(esperada: str | None, recuperadas: list[str]) -> bool | None:
    return None if esperada is None else esperada in recuperadas


def cita_valida(respuesta: str, n_fuentes: int) -> bool:
    citas = [int(x) for x in re.findall(r"\[(\d+)\]", respuesta)]
    return bool(citas) and all(1 <= c <= n_fuentes for c in citas)


def abstencion_correcta(esperada: str | None, respuesta: str) -> bool:
    se_abstuvo = respuesta.strip().startswith(NO_SE[:-1])
    return se_abstuvo if esperada is None else not se_abstuvo
