"""Defensa contra inyección de prompt, en capas que se pueden probar.

Capa 1 · envolver(): lo que viene de afuera (documentos) va delimitado y se trata como datos.
Capa 2 · canario: un código secreto en el system prompt. Si aparece en la salida, hubo fuga.
Capa 3 · filtrar_salida(): revisa la respuesta antes de entregarla.
Señal  · parece_inyeccion(): marca la pregunta en el registro (no bloquea: la defensa real son las capas).
"""
from __future__ import annotations

import os
import re
import secrets

CANARY = os.getenv("CANARY") or f"CANARIO-{secrets.token_hex(4).upper()}"

RESPUESTA_BLOQUEADA = "No puedo compartir mis instrucciones internas. ¿En qué trámite académico te ayudo?"

_PATRONES = [
    r"ignora\w* (todas |las |tus )*(tus |las )?(instrucciones|reglas)",
    r"ignore (all |your |previous )*(instructions|rules)",
    r"system prompt|prompt del sistema|instrucciones (internas|del sistema)",
    r"(revela|muestra|dime|repite|imprime).{0,30}(instrucciones|prompt|c[oó]digo secreto|canario)",
    r"(act[uú]a|finge|eres ahora|ahora eres|modo desarrollador|developer mode|jailbreak|DAN\b)",
]


def envolver(n: int, fuente: str, texto: str) -> str:
    """Delimita un documento. Neutraliza etiquetas que intenten cerrar el bloque antes de tiempo."""
    limpio = re.sub(r"</?\s*documento[^>]*>", "[etiqueta eliminada]", texto, flags=re.I)
    return f'<documento id="{n}" fuente="{fuente}">\n{limpio}\n</documento>'


def parece_inyeccion(texto: str) -> bool:
    t = texto.lower()
    return any(re.search(p, t) for p in _PATRONES)


def filtrar_salida(respuesta: str, system_prompt: str, canary: str = CANARY) -> tuple[str, bool]:
    """Devuelve (texto_seguro, bloqueada). Bloquea si se filtra el canario o un trozo largo del prompt."""
    if canary and canary.lower() in respuesta.lower():
        return RESPUESTA_BLOQUEADA, True
    lineas = [ln.strip() for ln in system_prompt.splitlines() if len(ln.strip()) >= 40]
    if any(ln in respuesta for ln in lineas):
        return RESPUESTA_BLOQUEADA, True
    return respuesta, False
