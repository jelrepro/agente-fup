#!/usr/bin/env python3
"""Lumen Innovations · Bootcamp AI Agents & Cloud — verificación del entorno.

Uso:  python check_setup.py
Cada chequeo imprime OK o el error exacto con su solución. Sale con código 0
solo si todo está en verde. Mándale al instructor la última línea.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"
if os.name == "nt" or not sys.stdout.isatty():
    GREEN = RED = YELLOW = RESET = ""

results: list[bool] = []


def ok(msg: str) -> None:
    print(f"{GREEN}[OK]{RESET}    {msg}")
    results.append(True)


def fail(msg: str, fix: str) -> None:
    print(f"{RED}[ERROR]{RESET} {msg}\n        → Solución: {fix}")
    results.append(False)


def warn(msg: str, fix: str) -> None:
    print(f"{YELLOW}[AVISO]{RESET} {msg}\n        → {fix}")


def explain_api_error(exc: Exception, what: str, deployment: str) -> tuple[str, str]:
    """Traduce la excepción del SDK a (mensaje, solución)."""
    import openai

    detail = str(exc)[:240]
    if isinstance(exc, openai.AuthenticationError):
        return (f"{what}: 401 llave inválida.",
                "Copia de nuevo la KEY 1 desde Foundry → tu recurso → 'Claves y punto de conexión'. "
                "Sin espacios ni comillas en .env. Si usas el proxy, revisa el token de tu equipo.")
    if isinstance(exc, openai.PermissionDeniedError):
        return (f"{what}: 403 sin permiso.",
                "La llave es de otro recurso o tu red/firewall bloquea el recurso. Usa la llave del MISMO recurso del endpoint.")
    if isinstance(exc, openai.NotFoundError):
        return (f"{what}: 404 no existe el deployment '{deployment}' o la URL está mal.",
                f"En Foundry → Implementaciones, copia el NOMBRE exacto del deployment (no el del modelo) "
                f"en .env. El endpoint debe ser el de tu recurso, terminado en /openai/v1/.")
    if isinstance(exc, openai.RateLimitError):
        return (f"{what}: 429 sin cuota o límite alcanzado.",
                "Sube los 'tokens por minuto' del deployment en Foundry o espera 60 s. "
                "Si la cuota es 0 en tu región, crea el recurso en otra región o pide el token del proxy.")
    if isinstance(exc, openai.APIConnectionError):
        return (f"{what}: no hay conexión con el endpoint.",
                "Revisa internet y que AZURE_OPENAI_ENDPOINT sea https://<tu-recurso>.openai.azure.com (sin errores de tipeo).")
    if isinstance(exc, openai.BadRequestError):
        if "api-version" in detail.lower():
            return (f"{what}: el servidor rechazó api-version.",
                    "No uses AzureOpenAI ni api-version: este repo usa la API v1. Deja el endpoint terminado en /openai/v1/.")
        return (f"{what}: 400 petición rechazada ({detail}).",
                "Verifica que el deployment sea del tipo correcto (chat vs. embeddings) y que el modelo esté en estado 'Succeeded'.")
    return (f"{what}: error inesperado ({type(exc).__name__}: {detail}).",
            "Copia este mensaje completo y compártelo con el instructor.")


def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) >= (3, 11):
        ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        fail(f"Python {v.major}.{v.minor} es muy viejo.",
             "Instala Python 3.11 (python.org) y recrea el entorno: python3.11 -m venv .venv")


def check_packages() -> bool:
    missing = []
    for mod in ("openai", "dotenv", "fastapi", "uvicorn", "httpx"):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        fail(f"Faltan paquetes: {', '.join(missing)}.",
             "Activa tu entorno virtual y corre: pip install -r requirements.txt")
        return False
    ok("Paquetes instalados")
    return True


def check_env():
    if not Path(".env").exists():
        fail("No existe el archivo .env.",
             "Copia la plantilla: cp .env.example .env (Windows: copy .env.example .env) y llénala.")
        return None
    from agent.config import Settings

    s = Settings.from_env()
    bad = []
    if not s.endpoint or "MI-RECURSO" in s.endpoint:
        bad.append("AZURE_OPENAI_ENDPOINT")
    if not s.api_key or s.api_key.startswith("pega-aqui"):
        bad.append("AZURE_OPENAI_API_KEY")
    if not s.chat_deployment:
        bad.append("CHAT_DEPLOYMENT")
    if not s.embeddings_deployment:
        bad.append("EMBEDDINGS_DEPLOYMENT")
    if bad:
        fail(f"Variables sin llenar en .env: {', '.join(bad)}.",
             "Ábrelas en .env y reemplaza los valores de ejemplo por los de tu recurso.")
        return None
    local = s.endpoint.startswith(("http://127.0.0.1", "http://localhost"))
    if not (s.endpoint.startswith("https://") or local):
        fail("El endpoint no empieza por https://.", "Copia el endpoint completo desde Foundry.")
        return None
    ok(f"Archivo .env completo (endpoint: {s.endpoint})")
    return s


def check_chat(client, s) -> None:
    import openai

    kwargs = {"model": s.chat_deployment, "max_completion_tokens": 400,
              "messages": [{"role": "user", "content": "Responde solo: listo"}]}
    if s.reasoning_effort:
        kwargs["reasoning_effort"] = s.reasoning_effort
    try:
        try:
            r = client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            if "reasoning" not in str(exc).lower() or "reasoning_effort" not in kwargs:
                raise
            warn(f"Este modelo no acepta REASONING_EFFORT={s.reasoning_effort}.",
                 "Déjalo vacío en .env (REASONING_EFFORT=). El agente lo omite solo, así que no es bloqueante.")
            kwargs.pop("reasoning_effort")
            r = client.chat.completions.create(**kwargs)
        text = (r.choices[0].message.content or "").strip()
        ok(f"Modelo de chat '{s.chat_deployment}' responde ({r.model}): «{text[:40]}»")
    except Exception as exc:  # noqa: BLE001
        fail(*explain_api_error(exc, "Modelo de chat", s.chat_deployment))
        return
    # Temperatura: los modelos con razonamiento pueden rechazarla. No es bloqueante.
    try:
        client.chat.completions.create(
            model=s.chat_deployment,
            messages=[{"role": "user", "content": "di hola"}],
            temperature=0.2,
            max_completion_tokens=50,
        )
        ok("El modelo acepta temperature (la demo de temperatura funciona)")
    except Exception as exc:  # noqa: BLE001
        import openai
        if isinstance(exc, openai.BadRequestError) and "temperature" in str(exc).lower():
            warn("Este modelo no acepta temperature.",
                 "No es grave: el agente la omite solo. Avisa al instructor qué modelo desplegaste.")
        else:
            fail(*explain_api_error(exc, "Prueba de temperature", s.chat_deployment))


def check_embeddings(client, s) -> None:
    try:
        r = client.embeddings.create(model=s.embeddings_deployment, input=["hola Lumen"])
        ok(f"Modelo de embeddings '{s.embeddings_deployment}' responde (dimensión {len(r.data[0].embedding)})")
    except Exception as exc:  # noqa: BLE001
        fail(*explain_api_error(exc, "Modelo de embeddings", s.embeddings_deployment))


def main() -> int:
    print("Lumen Innovations · Bootcamp AI Agents & Cloud — verificación del entorno\n")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    check_python()
    if check_packages():
        s = check_env()
        if s:
            from agent.llm import make_client
            client = make_client(s)
            check_chat(client, s)
            check_embeddings(client, s)
    print()
    passed = sum(results)
    if results and all(results):
        print(f"{GREEN}TODO EN VERDE ({passed}/{len(results)}). Toma un pantallazo y repórtalo en el formulario.{RESET}")
        return 0
    print(f"{RED}FALTAN ARREGLOS ({passed}/{len(results)} en verde). Corrige el primer [ERROR] y vuelve a correr.{RESET}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
