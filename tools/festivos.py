"""Herramientas del agente (tool calling).

El modelo solo PIDE la herramienta; este código valida, ejecuta y responde.
Ambas herramientas son de solo lectura: no escriben ni borran nada (mínimo privilegio).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx

BOGOTA = timezone(timedelta(hours=-5))          # Colombia no tiene horario de verano
NAGER_URL = "https://date.nager.at/api/v3/PublicHolidays/{anio}/CO"
TIMEOUT_S = 5.0

TOOLS_SCHEMA = [
    {"type": "function", "function": {
        "name": "festivos_colombia",
        "description": "Devuelve los días festivos oficiales de Colombia de un año. Úsala para saber si una "
                       "fecha es festiva o cuáles son los festivos. No sirve para trámites académicos.",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["anio"],
                       "properties": {"anio": {"type": "integer", "minimum": 2000, "maximum": 2100,
                                               "description": "Año de cuatro dígitos, p. ej. 2026"}}}}},
    {"type": "function", "function": {
        "name": "fecha_actual",
        "description": "Devuelve la fecha y el día de la semana de hoy en Colombia.",
        "parameters": {"type": "object", "additionalProperties": False, "properties": {}}}},
]


def festivos_colombia(anio, mes=None, http_get=httpx.get) -> dict:
    # 1. Validar antes de llamar (nunca se llama a la API con argumentos imposibles)
    try:
        anio = int(anio)
        mes = None if mes is None else int(mes)
    except (TypeError, ValueError):
        return {"error": "argumentos inválidos: 'anio' y 'mes' deben ser números"}
    if not 2020 <= anio <= 2035:
        return {"error": f"argumentos inválidos: el año {anio} está fuera del rango 2020-2035"}
    if mes is not None and not 1 <= mes <= 12:
        return {"error": f"argumentos inválidos: el mes {mes} no existe"}
    # 2. Llamar con tiempo límite y 3. traducir el error a una frase
    try:
        r = http_get(NAGER_URL.format(anio=anio), timeout=TIMEOUT_S)
    except httpx.TimeoutException:
        return {"error": f"el servicio de festivos no respondió en {TIMEOUT_S:.0f} s"}
    except httpx.HTTPError:
        return {"error": "no hay conexión con el servicio de festivos"}
    if r.status_code == 404:
        return {"error": f"el servicio no tiene festivos para {anio}"}
    if r.status_code != 200:
        return {"error": f"el servicio de festivos está caído (HTTP {r.status_code})"}
    try:
        data = [{"fecha": d["date"], "nombre": d["localName"]} for d in r.json()]
        if mes is not None:
            data = [d for d in data if int(d["fecha"][5:7]) == mes]
        return {"anio": anio, "mes": mes, "festivos": data}
    except (ValueError, KeyError, TypeError):
        return {"error": "el servicio de festivos devolvió una respuesta que no se entiende"}


def fecha_actual() -> dict:
    dias = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    hoy = datetime.now(BOGOTA)
    return {"fecha": hoy.strftime("%Y-%m-%d"), "dia_semana": dias[hoy.weekday()]}


REGISTRY = {"festivos_colombia": festivos_colombia, "fecha_actual": fecha_actual}


def run_tool(name: str, arguments: str) -> dict:
    """Ejecuta una herramienta pedida por el modelo. Nunca lanza excepción."""
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"la herramienta '{name}' no existe"}
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return {"error": "argumentos inválidos: no son un JSON de objeto"}
    permitidos = next(t["function"]["parameters"]["properties"].keys()
                      for t in TOOLS_SCHEMA if t["function"]["name"] == name)
    extra = set(args) - set(permitidos)
    if extra:
        return {"error": f"argumentos inválidos: {', '.join(sorted(extra))} no están permitidos"}
    try:
        return fn(**args)
    except TypeError:
        return {"error": "argumentos inválidos para la herramienta"}
